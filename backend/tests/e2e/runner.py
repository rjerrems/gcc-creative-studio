#!/usr/bin/env python3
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
"""Standalone E2E Test Suite Runner & Forensic Audit Reporter.

Executes all four tiers of the opaque-box test suite:
- Tier 1: Baseline Feature Coverage (100 tests)
- Tier 2: Boundary & Negative Cases (100 tests)
- Tier 3: Pairwise Cross-Feature Interactions (20 tests)
- Tier 4: Real-World Enterprise Scenarios (10 tests)
Total: 230 tests.
"""

import sys
from pathlib import Path
import pytest

E2E_DIR = Path(__file__).resolve().parent


def run_e2e_suite():
    """Executes the E2E test suite and outputs the summary report."""
    print("=" * 80)
    print("  GCC CREATIVE STUDIO: DUAL-TRACK OPAQUE-BOX E2E TEST SUITE RUNNER")
    print("=" * 80)
    print(f"Target directory: {E2E_DIR}")
    print()

    args = [
        str(E2E_DIR),
        "-v",
        "--tb=short",
        "-ra",
    ]

    retcode = pytest.main(args)
    return retcode


if __name__ == "__main__":
    sys.exit(run_e2e_suite())
