# Copyright 2024 The TensorFlow Authors. All Rights Reserved.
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

"""Distance estimation operations for crowd analysis.

This module provides various methods for estimating inter-person distances
in urban environments, including:
- Pixel-space distance calculation
- Metric distance estimation using camera calibration
- Homography-based ground plane projection
- Monocular depth-based distance estimation
"""

from typing import Dict, Optional, Tuple

import numpy as np
import tensorflow as tf


def compute_box_centers(
    boxes: tf.Tensor,
    use_bottom_center: bool = True
) -> tf.Tensor:
  """Compute center points of bounding boxes.

  Args:
    boxes: Bounding boxes with shape [..., 4] in [ymin, xmin, ymax, xmax] format.
    use_bottom_center: If True, use bottom center (feet position) instead of
                       box center. This is more accurate for ground plane distance.

  Returns:
    Center points with shape [..., 2] in [y, x] format.
  """
  ymin = boxes[..., 0]
  xmin = boxes[..., 1]
  ymax = boxes[..., 2]
  xmax = boxes[..., 3]

  center_x = (xmin + xmax) / 2

  if use_bottom_center:
    # Use bottom center (approximate feet position)
    center_y = ymax
  else:
    # Use box center
    center_y = (ymin + ymax) / 2

  return tf.stack([center_y, center_x], axis=-1)


def compute_pixel_distance_matrix(
    boxes: tf.Tensor,
    use_bottom_center: bool = True
) -> tf.Tensor:
  """Compute pairwise pixel distances between box centers.

  Args:
    boxes: Bounding boxes with shape [batch, num_boxes, 4].
    use_bottom_center: Whether to use bottom center of boxes.

  Returns:
    Distance matrix with shape [batch, num_boxes, num_boxes].
  """
  centers = compute_box_centers(boxes, use_bottom_center)  # [batch, num_boxes, 2]

  # Expand for broadcasting
  centers_i = tf.expand_dims(centers, 2)  # [batch, num_boxes, 1, 2]
  centers_j = tf.expand_dims(centers, 1)  # [batch, 1, num_boxes, 2]

  # Compute Euclidean distance
  diff = centers_i - centers_j
  distances = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1) + 1e-8)

  return distances


def estimate_depth_from_box_size(
    boxes: tf.Tensor,
    reference_height: float = 1.7,
    focal_length: float = 1000.0,
    image_height: int = 640
) -> tf.Tensor:
  """Estimate depth (distance from camera) based on bounding box height.

  Uses the pinhole camera model: depth = focal_length * real_height / pixel_height

  Args:
    boxes: Bounding boxes with shape [..., 4] in normalized [ymin, xmin, ymax, xmax] format.
    reference_height: Reference person height in meters.
    focal_length: Camera focal length in pixels.
    image_height: Image height in pixels.

  Returns:
    Estimated depths with shape [...].
  """
  ymin = boxes[..., 0]
  ymax = boxes[..., 2]

  # Convert normalized box height to pixel height
  box_height_normalized = ymax - ymin
  box_height_pixels = box_height_normalized * image_height

  # Estimate depth using pinhole model
  # Add small epsilon to avoid division by zero
  depth = focal_length * reference_height / (box_height_pixels + 1e-6)

  return depth


def compute_metric_distance_matrix(
    boxes: tf.Tensor,
    image_height: int = 640,
    image_width: int = 640,
    focal_length: float = 1000.0,
    reference_height: float = 1.7
) -> tf.Tensor:
  """Compute metric (real-world) distance matrix between persons.

  This function estimates 3D positions of persons and computes their
  pairwise distances in meters.

  Args:
    boxes: Bounding boxes with shape [batch, num_boxes, 4] in normalized format.
    image_height: Image height in pixels.
    image_width: Image width in pixels.
    focal_length: Camera focal length in pixels.
    reference_height: Reference person height in meters.

  Returns:
    Distance matrix with shape [batch, num_boxes, num_boxes] in meters.
  """
  # Get bottom centers (feet positions)
  centers = compute_box_centers(boxes, use_bottom_center=True)

  # Estimate depth for each person
  depths = estimate_depth_from_box_size(
      boxes, reference_height, focal_length, image_height)

  # Convert normalized image coordinates to pixel coordinates
  centers_y = centers[..., 0] * image_height
  centers_x = centers[..., 1] * image_width

  # Convert to camera coordinates (assuming principal point at image center)
  cx = image_width / 2.0
  cy = image_height / 2.0

  # X = (u - cx) * Z / focal_length
  # Y = (v - cy) * Z / focal_length (assuming Y points down in image)
  # Z = depth
  X = (centers_x - cx) * depths / focal_length
  Y = (centers_y - cy) * depths / focal_length
  Z = depths

  # Stack to 3D positions
  positions_3d = tf.stack([X, Y, Z], axis=-1)  # [batch, num_boxes, 3]

  # Compute pairwise 3D distances
  pos_i = tf.expand_dims(positions_3d, 2)  # [batch, num_boxes, 1, 3]
  pos_j = tf.expand_dims(positions_3d, 1)  # [batch, 1, num_boxes, 3]

  diff = pos_i - pos_j
  distances = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1) + 1e-8)

  return distances


def apply_homography(
    points: tf.Tensor,
    homography: tf.Tensor
) -> tf.Tensor:
  """Apply homography transformation to 2D points.

  Args:
    points: 2D points with shape [..., 2] in [y, x] format.
    homography: 3x3 homography matrix.

  Returns:
    Transformed points with shape [..., 2].
  """
  # Convert to homogeneous coordinates
  ones = tf.ones_like(points[..., :1])
  points_homo = tf.concat([points[..., 1:2], points[..., :1], ones], axis=-1)

  # Apply homography
  points_homo = tf.reshape(points_homo, [-1, 3])
  transformed = tf.matmul(points_homo, tf.transpose(homography))
  transformed = tf.reshape(transformed, tf.shape(points)[:-1].concatenate([3]))

  # Convert back from homogeneous
  w = transformed[..., 2:3]
  x = transformed[..., 0:1] / (w + 1e-8)
  y = transformed[..., 1:2] / (w + 1e-8)

  return tf.concat([y, x], axis=-1)


def compute_ground_plane_distance_matrix(
    boxes: tf.Tensor,
    homography: tf.Tensor,
    use_bottom_center: bool = True
) -> tf.Tensor:
  """Compute distance matrix using ground plane homography.

  This method projects image coordinates to a top-down view of the
  ground plane using a pre-computed homography matrix.

  Args:
    boxes: Bounding boxes with shape [batch, num_boxes, 4].
    homography: 3x3 homography matrix for ground plane projection.
    use_bottom_center: Whether to use bottom center of boxes.

  Returns:
    Distance matrix in ground plane coordinates.
  """
  # Get image plane points (feet positions)
  image_points = compute_box_centers(boxes, use_bottom_center)

  # Project to ground plane
  ground_points = apply_homography(image_points, homography)

  # Compute distances in ground plane
  points_i = tf.expand_dims(ground_points, 2)
  points_j = tf.expand_dims(ground_points, 1)

  diff = points_i - points_j
  distances = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1) + 1e-8)

  return distances


def classify_social_distance(
    distance_matrix: tf.Tensor,
    thresholds: Tuple[float, float, float] = (1.0, 2.0, 4.0)
) -> tf.Tensor:
  """Classify distances into social distance categories.

  Categories:
    0: Too close (< threshold[0])
    1: Close (threshold[0] <= d < threshold[1])
    2: Safe (threshold[1] <= d < threshold[2])
    3: Far (>= threshold[2])

  Args:
    distance_matrix: Distance matrix with shape [...].
    thresholds: Tuple of distance thresholds in meters.

  Returns:
    Category indices with same shape as distance_matrix.
  """
  categories = tf.zeros_like(distance_matrix, dtype=tf.int32)

  # Classify based on thresholds
  categories = tf.where(
      distance_matrix >= thresholds[0],
      tf.ones_like(categories),
      categories)
  categories = tf.where(
      distance_matrix >= thresholds[1],
      tf.ones_like(categories) * 2,
      categories)
  categories = tf.where(
      distance_matrix >= thresholds[2],
      tf.ones_like(categories) * 3,
      categories)

  return categories


def compute_density_map(
    boxes: tf.Tensor,
    image_height: int,
    image_width: int,
    output_stride: int = 4,
    sigma: float = 15.0
) -> tf.Tensor:
  """Generate a crowd density map from bounding boxes.

  Args:
    boxes: Bounding boxes with shape [batch, num_boxes, 4] in normalized format.
    image_height: Image height.
    image_width: Image width.
    output_stride: Stride of output density map relative to input.
    sigma: Standard deviation of Gaussian kernel for each person.

  Returns:
    Density map with shape [batch, H/stride, W/stride, 1].
  """
  batch_size = tf.shape(boxes)[0]
  num_boxes = tf.shape(boxes)[1]

  out_height = image_height // output_stride
  out_width = image_width // output_stride

  # Get box centers
  centers = compute_box_centers(boxes, use_bottom_center=False)

  # Scale centers to output resolution
  centers_scaled = centers * tf.cast(
      tf.stack([out_height, out_width]), tf.float32)

  # Create coordinate grids
  y_coords = tf.range(out_height, dtype=tf.float32)
  x_coords = tf.range(out_width, dtype=tf.float32)
  yy, xx = tf.meshgrid(y_coords, x_coords, indexing='ij')

  # Reshape for broadcasting
  yy = tf.reshape(yy, [1, 1, out_height, out_width])
  xx = tf.reshape(xx, [1, 1, out_height, out_width])

  centers_y = tf.reshape(centers_scaled[..., 0], [batch_size, num_boxes, 1, 1])
  centers_x = tf.reshape(centers_scaled[..., 1], [batch_size, num_boxes, 1, 1])

  # Compute Gaussian for each person
  dist_sq = tf.square(yy - centers_y) + tf.square(xx - centers_x)
  gaussians = tf.exp(-dist_sq / (2 * sigma * sigma))

  # Sum all Gaussians
  density_map = tf.reduce_sum(gaussians, axis=1, keepdims=False)
  density_map = tf.expand_dims(density_map, axis=-1)

  return density_map


def count_close_contacts(
    distance_matrix: tf.Tensor,
    threshold: float = 2.0,
    valid_mask: Optional[tf.Tensor] = None
) -> tf.Tensor:
  """Count number of close contacts for each person.

  Args:
    distance_matrix: Distance matrix with shape [batch, num_persons, num_persons].
    threshold: Distance threshold for close contact.
    valid_mask: Optional mask for valid persons [batch, num_persons].

  Returns:
    Contact counts with shape [batch, num_persons].
  """
  # Create binary contact matrix (excluding self-contact)
  is_close = tf.cast(distance_matrix < threshold, tf.float32)

  # Zero out diagonal (self-contact)
  num_persons = tf.shape(distance_matrix)[1]
  identity = tf.eye(num_persons, dtype=tf.float32)
  identity = tf.expand_dims(identity, 0)  # [1, num_persons, num_persons]
  is_close = is_close * (1.0 - identity)

  # Apply valid mask if provided
  if valid_mask is not None:
    # Mask both dimensions
    mask_2d = tf.expand_dims(valid_mask, 2) * tf.expand_dims(valid_mask, 1)
    is_close = is_close * tf.cast(mask_2d, tf.float32)

  # Count contacts per person
  contact_counts = tf.reduce_sum(is_close, axis=2)

  return contact_counts


def analyze_crowd_distribution(
    boxes: tf.Tensor,
    image_height: int,
    image_width: int,
    grid_size: Tuple[int, int] = (4, 4)
) -> Dict[str, tf.Tensor]:
  """Analyze spatial distribution of crowd in image.

  Args:
    boxes: Bounding boxes with shape [batch, num_boxes, 4].
    image_height: Image height.
    image_width: Image width.
    grid_size: Grid size for spatial binning (rows, cols).

  Returns:
    Dictionary containing:
      - 'density_per_cell': Person count per grid cell [batch, rows, cols]
      - 'center_of_mass': Crowd center of mass [batch, 2]
      - 'spread': Spatial spread (std dev) of crowd [batch]
  """
  centers = compute_box_centers(boxes, use_bottom_center=False)

  # Compute center of mass
  valid_mask = tf.reduce_any(boxes > 0, axis=-1)
  valid_mask_float = tf.cast(valid_mask, tf.float32)
  num_valid = tf.reduce_sum(valid_mask_float, axis=1, keepdims=True) + 1e-6

  weighted_centers = centers * tf.expand_dims(valid_mask_float, -1)
  center_of_mass = tf.reduce_sum(weighted_centers, axis=1) / num_valid

  # Compute spread (standard deviation)
  diff_from_com = centers - tf.expand_dims(center_of_mass, 1)
  weighted_diff_sq = tf.square(diff_from_com) * tf.expand_dims(valid_mask_float, -1)
  variance = tf.reduce_sum(weighted_diff_sq, axis=[1, 2]) / (
      tf.squeeze(num_valid, 1) + 1e-6)
  spread = tf.sqrt(variance)

  # Compute density per grid cell
  rows, cols = grid_size
  cell_height = 1.0 / rows
  cell_width = 1.0 / cols

  # Assign each box to a cell
  cell_y = tf.cast(tf.minimum(centers[..., 0] / cell_height, rows - 1), tf.int32)
  cell_x = tf.cast(tf.minimum(centers[..., 1] / cell_width, cols - 1), tf.int32)
  cell_idx = cell_y * cols + cell_x

  # Count persons per cell
  batch_size = tf.shape(boxes)[0]
  num_cells = rows * cols

  # Use one-hot encoding and sum
  cell_one_hot = tf.one_hot(cell_idx, num_cells) * tf.expand_dims(valid_mask_float, -1)
  density_per_cell = tf.reduce_sum(cell_one_hot, axis=1)
  density_per_cell = tf.reshape(density_per_cell, [batch_size, rows, cols])

  return {
      'density_per_cell': density_per_cell,
      'center_of_mass': center_of_mass,
      'spread': spread,
  }
