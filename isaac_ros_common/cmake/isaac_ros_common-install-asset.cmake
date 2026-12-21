# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Check at build time: clearing the flag must retry an installation skipped by
# an earlier build, even when old asset files still exist.
if(NOT "$ENV{ISAAC_ROS_SKIP_ASSET_INSTALL}" STREQUAL "")
  message(STATUS "Skipping asset installation: ${INSTALL_SCRIPT}")
  return()
endif()

execute_process(COMMAND "${INSTALL_SCRIPT}" COMMAND_ERROR_IS_FATAL ANY)
file(TOUCH "${INSTALL_STAMP}")
