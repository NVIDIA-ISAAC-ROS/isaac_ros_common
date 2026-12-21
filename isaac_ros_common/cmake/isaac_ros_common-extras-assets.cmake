# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


# Create a target that installs a single asset file.
#  * An install script asset_scripts/{TARGET_NAME}.sh must be available.
#  * The script must support a "--print-install-paths" arg that does nothing except printing a
#    space-separated list of all outputs produced by the script. This is used to handle build
#    dependencies.
#  * Optional DEPENDS inputs (for example, an asset manifest) invalidate installed assets.
function(install_isaac_ros_asset TARGET_NAME)
  cmake_parse_arguments(PARSE_ARGV 1 ASSET "" "" "DEPENDS")

  set(INSTALL_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/asset_scripts/${TARGET_NAME}.sh")

  if(NOT EXISTS "${INSTALL_SCRIPT}")
    message(FATAL_ERROR "File not found: ${INSTALL_SCRIPT}")
  endif()

  set(INSTALL_INPUTS "${INSTALL_SCRIPT}" ${ASSET_DEPENDS})
  # Re-read the output list when a manifest or installer changes.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${INSTALL_INPUTS})

  message(STATUS "Install script path: ${INSTALL_SCRIPT}")

  # Dry-run the install script to get the expected output path
  execute_process(COMMAND
    "${INSTALL_SCRIPT}" --print-install-paths
    RESULT_VARIABLE DRYRUN_RESULT
    OUTPUT_VARIABLE DRYRUN_STDOUT
    ERROR_VARIABLE DRYRUN_STDERR
  )

  if(NOT ${DRYRUN_RESULT} STREQUAL "0")
    message(FATAL_ERROR "${DRYRUN_STDOUT}\n${DRYRUN_STDERR}")
  endif()

  # Make a CMAKE list out of the output paths
  string(REPLACE " " ";" OUTPUT_PATHS ${DRYRUN_STDOUT})

  message(STATUS "Installing asset: ${OUTPUT_PATHS}")

  # A successful verification may reuse unchanged files. Track completion separately
  # so their old timestamps do not cause installation on every subsequent build.
  set(INSTALL_STAMP "${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}.stamp")
  set(INSTALL_DRIVER "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/isaac_ros_common-install-asset.cmake")
  add_custom_command(
    OUTPUT "${INSTALL_STAMP}" ${OUTPUT_PATHS}
    COMMAND "${CMAKE_COMMAND}"
      "-DINSTALL_SCRIPT=${INSTALL_SCRIPT}" "-DINSTALL_STAMP=${INSTALL_STAMP}"
      -P "${INSTALL_DRIVER}"
    DEPENDS ${INSTALL_INPUTS} "${INSTALL_DRIVER}"
    VERBATIM
  )

  # Keep the outputs as dependencies so deleting an asset triggers installation.
  add_custom_target("${TARGET_NAME}" ALL DEPENDS "${INSTALL_STAMP}" ${OUTPUT_PATHS})

  # Register the install script as an ament resource such that it can
  # be retrieved by other packages.
  # Use the path where the script will live in the installed layout so that
  # consumers on the target system can discover and execute it.
  set(INSTALL_SCRIPT_INSTALLED "${CMAKE_INSTALL_PREFIX}/lib/${PROJECT_NAME}/${TARGET_NAME}.sh")
  message(STATUS "Registering ament resource: ${INSTALL_SCRIPT_INSTALLED} as ${TARGET_NAME}")
  ament_index_register_resource("${TARGET_NAME}" CONTENT "${INSTALL_SCRIPT_INSTALLED}")

endfunction()


# Return the install script path registered when installing the asset.
#
# :param VAR: The the output variable that will hold the path.
# :type VAR: string
# :param SCRIPT_NAME: The name of the script installed with install_isaac_ros_asset()
# :type VAR: string
# :param PACKAGE_NAME: The ROS2 package that installed the asset.
# :type VAR: string
function(get_isaac_ros_asset_install_script_path VAR SCRIPT_NAME PACKAGE_NAME)
  # Retrieve the script path from the ament index, under the name registered
  # during install_isaac_ros_asset().
  ament_index_get_resource(SCRIPT_PATH "${SCRIPT_NAME}" "${PACKAGE_NAME}")
  set(${VAR} ${SCRIPT_PATH} PARENT_SCOPE)
endfunction()
