# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Service for workbench project management."""


import asyncio
import logging
import os
import posixpath
import shutil
import subprocess
import tempfile
import urllib.parse
from urllib.parse import urlparse

import httpx
from fastapi import Depends
from google.cloud import storage

from src.common.storage_service import GcsService
from src.config.config_service import config_service
from src.workbench.schemas import TimelineRequest

logger = logging.getLogger(__name__)

# Security and resource limits for media downloads
MAX_ASSET_DOWNLOAD_BYTES = 250 * 1024 * 1024  # 250 MB max per asset
DOWNLOAD_TIMEOUT_SECONDS = 30.0
DOWNLOAD_CONNECT_TIMEOUT_SECONDS = 10.0

FORBIDDEN_HOSTS = {
    "169.254.169.254",
    "metadata.google.internal",
    "metadata",
    "127.0.0.1",
    "localhost",
    "::1",
    "0.0.0.0",
}


class WorkbenchService:
    def __init__(self, gcs_service: GcsService = Depends()):
        self.gcs_service = gcs_service
        self.storage_client = storage.Client()

    async def render_timeline(
        self, request: TimelineRequest
    ) -> tuple[str, str]:
        """Renders the timeline and returns (path_to_video, path_to_temp_dir).
        The caller is responsible for cleaning up the temp dir.
        """
        if not request.clips:
            raise ValueError("No clips provided")

        temp_dir = tempfile.mkdtemp(prefix="workbench_render_")
        try:
            # 1. Organize Clips
            video_clips = sorted(
                [c for c in request.clips if c.type == "video"],
                key=lambda x: x.start_time,
            )
            audio_clips = sorted(
                [c for c in request.clips if c.type == "audio"],
                key=lambda x: x.start_time,
            )

            if not video_clips:
                raise ValueError(
                    "No video clips found in timeline. At least one video clip is required.",
                )

            # 2. Download Assets (Deduplicated)
            url_to_local_path = {}
            all_unique_urls = set(c.url for c in request.clips)
            unique_urls_list = list(all_unique_urls)

            # Map URL to Input Index for FFmpeg
            url_to_input_idx = {
                url: i for i, url in enumerate(unique_urls_list)
            }

            for i, url in enumerate(unique_urls_list):
                parsed = urlparse(url)
                path_part = parsed.path
                ext = os.path.splitext(path_part)[1]
                if not ext:
                    if "wav" in url.lower():
                        ext = ".wav"
                    elif "mp3" in url.lower():
                        ext = ".mp3"
                    else:
                        ext = ".mp4"

                filename = f"asset_{i}{ext}"
                local_path = os.path.join(temp_dir, filename)
                await self._download_asset(url, local_path)
                url_to_local_path[url] = local_path

            output_path = os.path.join(temp_dir, "output.mp4")

            # 3. Inspect Media
            asset_info = {}
            for url in unique_urls_list:
                info = await self._get_media_info(url_to_local_path[url])
                asset_info[url] = {
                    "has_video": any(
                        s["codec_type"] == "video" for s in info["streams"]
                    ),
                    "has_audio": any(
                        s["codec_type"] == "audio" for s in info["streams"]
                    ),
                }

            # 4. Build FFmpeg Command
            input_args = []
            for url in unique_urls_list:
                input_args.extend(["-i", url_to_local_path[url]])

            filter_chains = []

            # --- Part A: Main Video Track (Concat) ---
            concat_v_in = []
            concat_a_in = []

            for i, clip in enumerate(video_clips):
                input_idx = url_to_input_idx[clip.url]
                info = asset_info[clip.url]

                # Video (Trim + SETPTS)
                v_label = f"[v{i}_trim]"
                if info["has_video"]:
                    filter_chains.append(
                        f"[{input_idx}:v]trim=start={clip.offset}:duration={clip.duration},setpts=PTS-STARTPTS{v_label}",
                    )
                else:
                    filter_chains.append(
                        f"color=s=1280x720:d={clip.duration}{v_label}"
                    )
                concat_v_in.append(v_label)

                # Audio (Trim + ASETPTS)
                a_label = f"[a{i}_trim]"
                # Mute video audio to allow separate audio tracks
                filter_chains.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={clip.duration}{a_label}",
                )
                concat_a_in.append(a_label)

            # Concat the Main Track
            v_main = "[v_main]"
            a_main_raw = "[a_main_raw]"

            concat_input_str = "".join(
                [f"{v}{a}" for v, a in zip(concat_v_in, concat_a_in)],
            )
            filter_chains.append(
                f"{concat_input_str}concat=n={len(video_clips)}:v=1:a=1{v_main}{a_main_raw}",
            )

            # --- Part B: Per-Track Audio Rendering ---
            # Group audio clips by trackIndex
            audio_tracks = {}
            for clip in audio_clips:
                audio_tracks.setdefault(clip.track_index, []).append(clip)

            audio_mix_inputs = [a_main_raw]

            for track_idx, clips in audio_tracks.items():
                # Sort clips by time
                clips.sort(key=lambda x: x.start_time)

                track_segments = []
                cursor_time = 0.0

                for k, clip in enumerate(clips):
                    # 1. Gap Handling
                    gap_duration = clip.start_time - cursor_time
                    if gap_duration > 0.01:  # Small tolerance
                        gap_label = f"[track{track_idx}_gap_{k}]"
                        filter_chains.append(
                            f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=duration={gap_duration}{gap_label}",
                        )
                        track_segments.append(gap_label)

                    # 2. Clip Processing
                    input_idx = url_to_input_idx[clip.url]
                    clip_label = f"[track{track_idx}_clip_{k}]"

                    # Ensure we have stereo audio
                    # aformat=channel_layouts=stereo ensures consistency for concat
                    filter_chains.append(
                        f"[{input_idx}:a]atrim=start={clip.offset}:duration={clip.duration},asetpts=PTS-STARTPTS,aformat=channel_layouts=stereo{clip_label}",
                    )
                    track_segments.append(clip_label)

                    cursor_time = clip.start_time + clip.duration

                # 3. Concat Track Segments
                if track_segments:
                    track_label = f"[track{track_idx}_out]"
                    # concat=v=0:a=1
                    seg_str = "".join(track_segments)
                    filter_chains.append(
                        f"{seg_str}concat=n={len(track_segments)}:v=0:a=1{track_label}",
                    )
                    audio_mix_inputs.append(track_label)

            # --- Part C: Final Mix ---
            if len(audio_mix_inputs) > 1:
                # duration=first ensures the audio tracks don't extend beyond the video
                # weights could be added here if needed, but default 1/N is safer now that we have fewer inputs
                # We can use dropout_transition=0 to avoid fade-outs on stream end
                filter_chains.append(
                    f"{''.join(audio_mix_inputs)}amix=inputs={len(audio_mix_inputs)}:duration=first:dropout_transition=0[a_final]",
                )
                map_a = "[a_final]"
            else:
                map_a = a_main_raw

            # Final Command
            full_filter = ";".join(filter_chains)

            cmd = [
                "ffmpeg",
                "-y",
                *input_args,
                "-filter_complex",
                full_filter,
                "-map",
                v_main,
                "-map",
                map_a,
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-shortest",
                output_path,
            ]

            logger.info("Running FFmpeg IDs: %s", [u for u in unique_urls_list])

            process = await asyncio.to_thread(
                subprocess.run,
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            if process.returncode != 0:
                logger.error("FFmpeg failed: %s", process.stderr.decode())
                raise RuntimeError(f"FFmpeg failed: {process.stderr.decode()}")

            return output_path, temp_dir

        except Exception as e:
            logger.error("Render failed: %s", e)
            if "temp_dir" in locals() and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)
            raise e

    async def _get_media_info(self, path: str) -> dict:
        import json

        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            path,
        ]
        process = await asyncio.to_thread(
            subprocess.run,
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if process.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {process.stderr.decode()}")

        return json.loads(process.stdout.decode())

    def _validate_media_url(self, url: str) -> tuple[str, str, str]:
        """Validates that a media URL targets an authorized GCS location within GENMEDIA_BUCKET.

        Args:
            url: The media URL to validate.

        Returns:
            tuple: (scheme, bucket_name, blob_name)

        Raises:
            ValueError: If the URL is empty, unsupported, targets an untrusted host,
                        attempts path traversal, or does not target GENMEDIA_BUCKET.
        """
        if not url or not url.strip():
            raise ValueError("Unauthorized media URL or storage location: Empty URL")

        if "\x00" in url or "%00" in url.lower():
            raise ValueError(
                "Unauthorized media URL or storage location: Null byte injection detected.",
            )

        if url.startswith("blob:"):
            raise ValueError(
                "Unauthorized media URL or storage location: Cannot render local blob URLs. Please upload assets to Cloud first.",
            )

        parsed = urlparse(url.strip())
        scheme = parsed.scheme.lower()

        if scheme not in ("gs", "https"):
            raise ValueError(
                f"Unauthorized media URL or storage location: Unsupported scheme '{scheme}'. Only 'gs' and 'https' are permitted.",
            )

        if parsed.username or parsed.password:
            raise ValueError(
                "Unauthorized media URL or storage location: Credentials in URL are forbidden.",
            )

        hostname = (parsed.hostname or "").lower()

        # Disallow metadata, loopback, and local hostnames
        if hostname in FORBIDDEN_HOSTS or hostname.endswith(".internal"):
            raise ValueError(
                f"Unauthorized media URL or storage location: Access to '{hostname}' is forbidden.",
            )

        allowed_bucket = (config_service.GENMEDIA_BUCKET or "").strip()
        if not allowed_bucket:
            raise ValueError(
                "Unauthorized media URL or storage location: GENMEDIA_BUCKET is not configured.",
            )

        if scheme == "gs":
            bucket_name = parsed.netloc
            if bucket_name != allowed_bucket:
                raise ValueError(
                    f"Unauthorized media URL or storage location: GCS bucket '{bucket_name}' does not match allowed bucket '{allowed_bucket}'.",
                )

            blob_path = parsed.path.lstrip("/")
            if not blob_path:
                raise ValueError(
                    "Unauthorized media URL or storage location: Missing blob path in GCS URI.",
                )

            # Path traversal protection
            norm_blob = posixpath.normpath(urllib.parse.unquote(blob_path))
            if (
                norm_blob.startswith("..")
                or norm_blob.startswith("/")
                or "/../" in norm_blob
                or norm_blob == "."
            ):
                raise ValueError(
                    "Unauthorized media URL or storage location: Path traversal detected in blob path.",
                )

            return ("gs", bucket_name, norm_blob)

        # scheme == "https"
        if parsed.port is not None and parsed.port != 443:
            raise ValueError(
                f"Unauthorized media URL or storage location: Non-standard HTTPS port '{parsed.port}' is forbidden.",
            )

        unquoted_path = urllib.parse.unquote(parsed.path)
        norm_path = posixpath.normpath(unquoted_path)

        # Check Path-Style GCS URL: https://storage.googleapis.com/{bucket}/{blob}
        if hostname == "storage.googleapis.com":
            expected_prefix = f"/{allowed_bucket}/"
            if norm_path == f"/{allowed_bucket}" or not norm_path.startswith(expected_prefix):
                raise ValueError(
                    f"Unauthorized media URL or storage location: HTTPS path must start with '{expected_prefix}', got '{norm_path}'.",
                )

            blob_path = norm_path[len(expected_prefix):]
            if not blob_path or blob_path == "/":
                raise ValueError(
                    "Unauthorized media URL or storage location: Missing object path in HTTPS URL.",
                )

            return ("https", allowed_bucket, blob_path)

        # Check Virtual-Hosted-Style GCS URL: https://{bucket}.storage.googleapis.com/{blob}
        if hostname == f"{allowed_bucket.lower()}.storage.googleapis.com":
            blob_path = norm_path.lstrip("/")
            if blob_path.startswith(f"{allowed_bucket}/"):
                blob_path = blob_path[len(f"{allowed_bucket}/"):].lstrip("/")

            if not blob_path or blob_path == ".":
                raise ValueError(
                    "Unauthorized media URL or storage location: Missing object path in HTTPS URL.",
                )

            if (
                blob_path.startswith("..")
                or blob_path.startswith("/")
                or "/../" in blob_path
                or norm_path == "."
            ):
                raise ValueError(
                    "Unauthorized media URL or storage location: Path traversal detected in blob path.",
                )

            return ("https", allowed_bucket, blob_path)

        raise ValueError(
            f"Unauthorized media URL or storage location: Untrusted host '{hostname}'. Only 'storage.googleapis.com' or '{allowed_bucket}.storage.googleapis.com' are allowed.",
        )

    async def _download_https_asset(self, url: str, dest: str):
        """Downloads an asset over HTTPS using strict security controls:
        - No redirects followed (follow_redirects=False)
        - Strict connect (10s) and total (30s) timeouts
        - Hard file size cap (250 MB)
        """
        timeout = httpx.Timeout(
            DOWNLOAD_TIMEOUT_SECONDS,
            connect=DOWNLOAD_CONNECT_TIMEOUT_SECONDS,
        )

        try:
            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=timeout,
            ) as client:
                async with client.stream("GET", url) as response:
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"Failed to download asset from storage: HTTP {response.status_code}",
                        )

                    # Validate Content-Length header if provided
                    content_length = response.headers.get("content-length")
                    if content_length:
                        try:
                            if int(content_length) > MAX_ASSET_DOWNLOAD_BYTES:
                                raise ValueError(
                                    f"Asset exceeds maximum allowed file size of {MAX_ASSET_DOWNLOAD_BYTES} bytes (exceeds maximum permitted size: {content_length})",
                                )
                        except (ValueError, TypeError) as val_err:
                            if "exceeds" in str(val_err):
                                raise val_err

                    # Stream download and verify cumulative byte count
                    downloaded_bytes = 0
                    with open(dest, "wb") as out_file:
                        async for chunk in response.aiter_bytes(chunk_size=65536):
                            downloaded_bytes += len(chunk)
                            if downloaded_bytes > MAX_ASSET_DOWNLOAD_BYTES:
                                raise ValueError(
                                    f"Asset exceeds maximum allowed file size of {MAX_ASSET_DOWNLOAD_BYTES} bytes (exceeds maximum permitted size)",
                                )
                            out_file.write(chunk)

        except Exception as e:
            # Clean up partially downloaded destination file if it exists
            if os.path.exists(dest):
                try:
                    os.remove(dest)
                except OSError:
                    pass
            logger.error("HTTPS asset download failed for URL %s: %s", url, e)
            raise e

    async def _download_asset(self, url: str, dest: str):
        """Validates and downloads a media asset to the destination file.
        Accepts only gs:// and verified GCS https:// URLs targeting GENMEDIA_BUCKET.
        """
        scheme, bucket_name, blob_name = self._validate_media_url(url)

        if scheme == "gs":
            gcs_uri = f"gs://{bucket_name}/{blob_name}"
            await asyncio.to_thread(self._download_gcs_blob, gcs_uri, dest)
        elif scheme == "https":
            await self._download_https_asset(url, dest)
        else:
            raise ValueError(
                f"Unauthorized media URL or storage location: Unsupported scheme '{scheme}'",
            )

    def _download_gcs_blob(self, gcs_uri: str, dest: str):
        try:
            bucket_name, blob_name = gcs_uri.replace("gs://", "").split("/", 1)
            bucket = self.storage_client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            blob.download_to_filename(dest)
        except Exception as e:
            logger.error("Failed to download GCS blob %s: %s", gcs_uri, e)
            raise e
