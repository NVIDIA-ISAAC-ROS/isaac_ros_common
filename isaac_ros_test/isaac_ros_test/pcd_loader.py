# SPDX-FileCopyrightText: NVIDIA CORPORATION & AFFILIATES
# Copyright (c) 2021-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Utilities to convert ROS 2 messages from PCD files."""

from pathlib import Path
from typing import Tuple

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header


class PCDLoader:
    """Class for PC Dloader utilities."""

    @staticmethod
    def get_relevant_properties_from_ascii_pcd(pcd_path: Path) -> Tuple:
        """
        Generate the PCD fields and the PCD data from a ASCII PCD file.

        This function serves a utility function for GeneratePointCloud2FromASCIIPCD.

        Parameters
        ----------
        pcd_path : Path
            The filepath to the PCD file that should be read

        Returns
        -------
        [Tuple][fields, data]
            The first element gives the fields that the PCD file has
            The second element gives the PCD data, in the order of first element.
            For example, if fields was 'x,y,z,rgb' the data will be formatted as: [[x,y,z,rgb]]

        """
        header = {}
        with open(pcd_path, 'r') as pcd_file:
            for line in pcd_file:
                parts = line.split()
                if not parts or parts[0].startswith('#'):
                    continue
                header[parts[0]] = parts[1:]
                if parts[0] == 'DATA':
                    break

            if header.get('DATA') != ['ascii']:
                raise ValueError('Expected DATA ascii in PCD header')
            data = [line.split() for line in pcd_file if line.strip()]

        fields = header['FIELDS']
        sizes = header['SIZE']
        types = header['TYPE']
        counts = header.get('COUNT', ['1'] * len(fields))

        # Only scalar 32-bit fields are supported by the PointCloud2 conversion.
        assert len(fields) == len(sizes) == len(types) == len(counts)
        assert all(field in ('x', 'y', 'z', 'rgb') for field in fields)
        assert all(int(size) == 4 for size in sizes)
        assert all(field_type in ('F', 'U') for field_type in types)
        assert all(int(count) == 1 for count in counts)

        # Convert the data to the necessary format
        for i in range(len(data)):
            for j in range(len(data[i])):
                if types[j] == 'F':
                    data[i][j] = np.float32(data[i][j])
                if types[j] == 'U':
                    data[i][j] = np.uintc(data[i][j])

        return fields, data

    def generate_pointcloud2_from_pcd_file(pcd_path: Path, cloud_frame: str) -> PointCloud2:
        """
        Generate a PointCloud2 message from a PCD file path and a coordinate frame.

        Note: this does not fill the timestamp of the message

        Parameters
        ----------
        pcd_path : Path
            The filepath to the PCD file that should be read
        cloud_frame : str
            The coordinate frame that the PointCloud is in
            Note: this does not create the necessary transform on the tf2 tree

        Returns
        -------
        [sensor_msgs.msg.PointCloud2]
            The PointCloud2 message that was generated

        """
        fields, data = PCDLoader.get_relevant_properties_from_ascii_pcd(
            pcd_path)
        point_fields = []

        # This can be hardcoded because of the above function
        # Note: we reinterpret a uint32 datatype as a float
        # This is fine since the bits are what's important
        size_of_float = 4
        float_data_type = 7

        # Add the point fields to message
        for i in range(len(fields)):
            point_fields.append(PointField(name=fields[i],
                                           offset=size_of_float * i,
                                           datatype=float_data_type, count=1))

        # Create an empty header and set the frame id
        cloud_header = Header()
        cloud_header.frame_id = cloud_frame
        return point_cloud2.create_cloud(cloud_header, point_fields, data)
