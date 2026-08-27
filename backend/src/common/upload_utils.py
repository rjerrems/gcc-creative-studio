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
"""Upload size limits and streaming byte-counted file reading utilities."""

import logging
from fastapi import HTTPException, UploadFile, status

logger = logging.getLogger(__name__)

# Standard media upload size limits
MAX_IMAGE_SIZE_BYTES: int = 25 * 1024 * 1024   # 25 MB
MAX_AUDIO_SIZE_BYTES: int = 25 * 1024 * 1024   # 25 MB
MAX_VIDEO_SIZE_BYTES: int = 100 * 1024 * 1024  # 100 MB

# Pillow decompression safeguard
MAX_IMAGE_PIXELS: int = 40_000_000             # 40 Megapixels

# Chunk size for streaming read
UPLOAD_CHUNK_SIZE: int = 1024 * 1024           # 1 MB


async def read_upload_file_with_limit(
    file: UploadFile,
    max_bytes: int,
    chunk_size: int = UPLOAD_CHUNK_SIZE,
    allow_empty: bool = False,
) -> bytes:
    """Reads an UploadFile in chunks with strict byte limit enforcement.

    If file.size is reported and exceeds max_bytes, reading is immediately aborted
    and HTTPException(413) is raised. As chunks are read, cumulative byte count is
    tracked, raising HTTPException(413) if the threshold is breached.
    If 0 bytes are read and allow_empty is False, HTTPException(400) is raised.

    Args:
        file: The FastAPI UploadFile instance.
        max_bytes: Maximum allowed size in bytes.
        chunk_size: Streaming chunk size in bytes (default: 1 MB).
        allow_empty: Whether to permit 0-byte files (default: False).

    Returns:
        The bytes read from the file.

    Raises:
        HTTPException(status_code=413): If file size exceeds max_bytes.
        HTTPException(status_code=400): If file is 0 bytes and allow_empty is False.
    """
    # Phase 1: Header-based fast check if Content-Length / file.size is supplied
    file_size = getattr(file, "size", None)
    if isinstance(file_size, int) and file_size > max_bytes:
        logger.warning(
            "Upload rejected: reported file size %d exceeds limit of %d bytes",
            file_size,
            max_bytes,
        )
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File size exceeds maximum allowable limit of {max_bytes} bytes ({max_bytes // (1024 * 1024)} MB).",
        )

    # Phase 2: Chunked streaming read with cumulative counter
    chunks: list[bytes] = []
    bytes_read: int = 0

    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        bytes_read += len(chunk)
        if bytes_read > max_bytes:
            logger.warning(
                "Upload aborted: cumulative bytes read %d exceeds limit of %d bytes",
                bytes_read,
                max_bytes,
            )
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File size exceeds maximum allowable limit of {max_bytes} bytes ({max_bytes // (1024 * 1024)} MB).",
            )
        chunks.append(chunk)
        if len(chunk) < chunk_size:
            break

    if bytes_read == 0 and not allow_empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot upload an empty file.",
        )

    return b"".join(chunks)
