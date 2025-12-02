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

"""Data loader for crowd analysis.

This module provides data loading and preprocessing for crowd analysis tasks,
including parsing annotations for:
- Person bounding boxes
- Age labels (groups or exact age)
- Gender labels
- Behavior labels
- Distance annotations
"""

from typing import Dict, List, Optional, Tuple

import tensorflow as tf

from official.vision.beta.dataloaders import parser
from official.vision.beta.ops import anchor
from official.vision.beta.ops import preprocess_ops


class CrowdAnalysisDecoder:
  """Decoder for crowd analysis TFRecord data.

  Expected TFRecord format:
    - image/encoded: JPEG encoded image
    - image/height: Image height
    - image/width: Image width
    - image/object/bbox/xmin: List of normalized xmin coordinates
    - image/object/bbox/xmax: List of normalized xmax coordinates
    - image/object/bbox/ymin: List of normalized ymin coordinates
    - image/object/bbox/ymax: List of normalized ymax coordinates
    - image/object/age: List of age group indices (0-4)
    - image/object/gender: List of gender indices (0=male, 1=female)
    - image/object/behavior: List of behavior indices (multi-hot encoded)
    - image/source_id: Unique image identifier
  """

  def __init__(self, regenerate_source_id: bool = False):
    """Initializes the decoder.

    Args:
      regenerate_source_id: Whether to regenerate source ID from filename.
    """
    self._regenerate_source_id = regenerate_source_id

  def decode(self, serialized_example: tf.Tensor) -> Dict[str, tf.Tensor]:
    """Decodes a serialized TFRecord example.

    Args:
      serialized_example: Serialized TFRecord example.

    Returns:
      Dictionary of decoded tensors.
    """
    keys_to_features = {
        'image/encoded': tf.io.FixedLenFeature((), tf.string, default_value=''),
        'image/height': tf.io.FixedLenFeature((), tf.int64, default_value=0),
        'image/width': tf.io.FixedLenFeature((), tf.int64, default_value=0),
        'image/source_id': tf.io.FixedLenFeature((), tf.string, default_value=''),
        'image/object/bbox/xmin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/xmax': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/ymin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/ymax': tf.io.VarLenFeature(tf.float32),
        'image/object/class/label': tf.io.VarLenFeature(tf.int64),
        'image/object/age': tf.io.VarLenFeature(tf.int64),
        'image/object/gender': tf.io.VarLenFeature(tf.int64),
        'image/object/behavior': tf.io.VarLenFeature(tf.int64),
        'image/object/is_crowd': tf.io.VarLenFeature(tf.int64),
    }

    parsed = tf.io.parse_single_example(serialized_example, keys_to_features)

    # Decode image
    image = tf.io.decode_image(parsed['image/encoded'], channels=3)
    image.set_shape([None, None, 3])

    # Get image dimensions
    height = tf.cast(parsed['image/height'], tf.int32)
    width = tf.cast(parsed['image/width'], tf.int32)

    # Parse bounding boxes
    xmin = tf.sparse.to_dense(parsed['image/object/bbox/xmin'])
    xmax = tf.sparse.to_dense(parsed['image/object/bbox/xmax'])
    ymin = tf.sparse.to_dense(parsed['image/object/bbox/ymin'])
    ymax = tf.sparse.to_dense(parsed['image/object/bbox/ymax'])

    # Stack to [num_boxes, 4] format: [ymin, xmin, ymax, xmax]
    boxes = tf.stack([ymin, xmin, ymax, xmax], axis=-1)

    # Parse labels
    classes = tf.sparse.to_dense(parsed['image/object/class/label'])
    classes = tf.cast(classes, tf.int32)

    # Parse age labels
    ages = tf.sparse.to_dense(parsed['image/object/age'])
    ages = tf.cast(ages, tf.int32)

    # Parse gender labels
    genders = tf.sparse.to_dense(parsed['image/object/gender'])
    genders = tf.cast(genders, tf.int32)

    # Parse behavior labels (multi-hot encoded)
    behaviors = tf.sparse.to_dense(parsed['image/object/behavior'])
    behaviors = tf.cast(behaviors, tf.int32)

    # Parse crowd flag
    is_crowd = tf.sparse.to_dense(parsed['image/object/is_crowd'])
    is_crowd = tf.cast(is_crowd, tf.bool)

    # Source ID
    source_id = parsed['image/source_id']
    if self._regenerate_source_id:
      source_id = tf.strings.as_string(
          tf.strings.to_hash_bucket_fast(source_id, 2**63 - 1))

    return {
        'image': image,
        'height': height,
        'width': width,
        'source_id': source_id,
        'boxes': boxes,
        'classes': classes,
        'ages': ages,
        'genders': genders,
        'behaviors': behaviors,
        'is_crowd': is_crowd,
    }


class CrowdAnalysisParser:
  """Parser for crowd analysis data.

  Handles data augmentation and preprocessing for crowd analysis training.
  """

  def __init__(
      self,
      output_size: Tuple[int, int],
      min_level: int = 3,
      max_level: int = 7,
      num_scales: int = 3,
      aspect_ratios: List[float] = None,
      anchor_size: float = 4.0,
      num_age_groups: int = 5,
      num_genders: int = 2,
      num_behaviors: int = 15,
      max_num_instances: int = 200,
      match_threshold: float = 0.5,
      unmatched_threshold: float = 0.4,
      aug_rand_hflip: bool = True,
      aug_scale_min: float = 0.8,
      aug_scale_max: float = 1.2,
      aug_rand_brightness: bool = True,
      aug_rand_contrast: bool = True,
      aug_rand_saturation: bool = True,
      skip_crowd_during_training: bool = True,
      dtype: str = 'float32'):
    """Initializes the parser.

    Args:
      output_size: Output image size (height, width).
      min_level: Minimum FPN level.
      max_level: Maximum FPN level.
      num_scales: Number of anchor scales.
      aspect_ratios: List of anchor aspect ratios.
      anchor_size: Base anchor size.
      num_age_groups: Number of age group categories.
      num_genders: Number of gender categories.
      num_behaviors: Number of behavior categories.
      max_num_instances: Maximum number of instances per image.
      match_threshold: IoU threshold for positive anchor matching.
      unmatched_threshold: IoU threshold for negative anchor matching.
      aug_rand_hflip: Whether to apply random horizontal flip.
      aug_scale_min: Minimum scale for random scaling.
      aug_scale_max: Maximum scale for random scaling.
      aug_rand_brightness: Whether to apply random brightness.
      aug_rand_contrast: Whether to apply random contrast.
      aug_rand_saturation: Whether to apply random saturation.
      skip_crowd_during_training: Whether to skip crowd annotations.
      dtype: Data type for output tensors.
    """
    self._output_size = output_size
    self._min_level = min_level
    self._max_level = max_level
    self._num_scales = num_scales
    self._aspect_ratios = aspect_ratios or [0.5, 1.0, 2.0]
    self._anchor_size = anchor_size
    self._num_age_groups = num_age_groups
    self._num_genders = num_genders
    self._num_behaviors = num_behaviors
    self._max_num_instances = max_num_instances
    self._match_threshold = match_threshold
    self._unmatched_threshold = unmatched_threshold
    self._aug_rand_hflip = aug_rand_hflip
    self._aug_scale_min = aug_scale_min
    self._aug_scale_max = aug_scale_max
    self._aug_rand_brightness = aug_rand_brightness
    self._aug_rand_contrast = aug_rand_contrast
    self._aug_rand_saturation = aug_rand_saturation
    self._skip_crowd_during_training = skip_crowd_during_training
    self._dtype = dtype

    # Build anchor labeler
    self._anchor_labeler = anchor.AnchorLabeler(
        match_threshold=match_threshold,
        unmatched_threshold=unmatched_threshold)

  def parse_fn(self, is_training: bool):
    """Returns a parsing function for the dataset.

    Args:
      is_training: Whether parsing for training.

    Returns:
      Parsing function.
    """
    def _parse(data: Dict[str, tf.Tensor]) -> Tuple[Dict, Dict]:
      return self._parse_train(data) if is_training else self._parse_eval(data)
    return _parse

  def _parse_train(
      self,
      data: Dict[str, tf.Tensor]
  ) -> Tuple[Dict[str, tf.Tensor], Dict[str, tf.Tensor]]:
    """Parse training data with augmentation.

    Args:
      data: Dictionary of decoded tensors.

    Returns:
      Tuple of (features, labels) dictionaries.
    """
    image = data['image']
    boxes = data['boxes']
    classes = data['classes']
    ages = data['ages']
    genders = data['genders']
    behaviors = data['behaviors']

    # Skip crowd instances if configured
    if self._skip_crowd_during_training:
      is_crowd = data.get('is_crowd', tf.zeros_like(classes, dtype=tf.bool))
      keep_mask = tf.logical_not(is_crowd)
      boxes = tf.boolean_mask(boxes, keep_mask)
      classes = tf.boolean_mask(classes, keep_mask)
      ages = tf.boolean_mask(ages, keep_mask)
      genders = tf.boolean_mask(genders, keep_mask)
      behaviors = tf.boolean_mask(behaviors, keep_mask)

    # Convert image to float
    image = tf.cast(image, tf.float32)

    # Random scale jittering
    image, boxes = preprocess_ops.random_scale_and_crop_image(
        image,
        boxes,
        output_size=self._output_size,
        scale_min=self._aug_scale_min,
        scale_max=self._aug_scale_max)

    # Random horizontal flip
    if self._aug_rand_hflip:
      image, boxes = preprocess_ops.random_horizontal_flip(image, boxes)

    # Color augmentation
    if self._aug_rand_brightness:
      image = tf.image.random_brightness(image, max_delta=0.2)
    if self._aug_rand_contrast:
      image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    if self._aug_rand_saturation:
      image = tf.image.random_saturation(image, lower=0.8, upper=1.2)

    # Clip image values
    image = tf.clip_by_value(image, 0.0, 255.0)

    # Normalize image
    image = preprocess_ops.normalize_image(image)

    # Cast to target dtype
    if self._dtype == 'bfloat16':
      image = tf.cast(image, tf.bfloat16)
    elif self._dtype == 'float16':
      image = tf.cast(image, tf.float16)

    # Pad instances to max_num_instances
    num_instances = tf.shape(boxes)[0]
    boxes = preprocess_ops.clip_or_pad_to_fixed_size(
        boxes, self._max_num_instances, 0.0)
    classes = preprocess_ops.clip_or_pad_to_fixed_size(
        classes, self._max_num_instances, -1)
    ages = preprocess_ops.clip_or_pad_to_fixed_size(
        ages, self._max_num_instances, -1)
    genders = preprocess_ops.clip_or_pad_to_fixed_size(
        genders, self._max_num_instances, -1)
    behaviors = preprocess_ops.clip_or_pad_to_fixed_size(
        behaviors, self._max_num_instances, 0)

    # Generate anchor boxes
    input_anchor = anchor.build_anchor_generator(
        min_level=self._min_level,
        max_level=self._max_level,
        num_scales=self._num_scales,
        aspect_ratios=self._aspect_ratios,
        anchor_size=self._anchor_size)

    anchor_boxes = input_anchor(self._output_size)

    # Generate anchor labels
    anchor_labels = self._anchor_labeler.label_anchors(
        anchor_boxes,
        boxes[:num_instances],
        classes[:num_instances])

    features = {
        'image': image,
        'anchor_boxes': anchor_boxes,
        'image_info': tf.constant(self._output_size + [1.0, 1.0]),
    }

    labels = {
        'cls_targets': anchor_labels['cls_targets'],
        'box_targets': anchor_labels['box_targets'],
        'cls_weights': anchor_labels['cls_weights'],
        'box_weights': anchor_labels['box_weights'],
        'boxes': boxes,
        'classes': classes,
        'ages': ages,
        'genders': genders,
        'behaviors': behaviors,
        'num_instances': num_instances,
    }

    return features, labels

  def _parse_eval(
      self,
      data: Dict[str, tf.Tensor]
  ) -> Tuple[Dict[str, tf.Tensor], Dict[str, tf.Tensor]]:
    """Parse evaluation data without augmentation.

    Args:
      data: Dictionary of decoded tensors.

    Returns:
      Tuple of (features, labels) dictionaries.
    """
    image = data['image']
    boxes = data['boxes']
    classes = data['classes']
    ages = data['ages']
    genders = data['genders']
    behaviors = data['behaviors']
    source_id = data['source_id']

    # Convert image to float and resize
    image = tf.cast(image, tf.float32)
    image, image_info = preprocess_ops.resize_and_crop_image(
        image,
        self._output_size,
        padded_size=self._output_size,
        aug_scale_min=1.0,
        aug_scale_max=1.0)

    # Normalize image
    image = preprocess_ops.normalize_image(image)

    # Cast to target dtype
    if self._dtype == 'bfloat16':
      image = tf.cast(image, tf.bfloat16)
    elif self._dtype == 'float16':
      image = tf.cast(image, tf.float16)

    # Generate anchor boxes
    input_anchor = anchor.build_anchor_generator(
        min_level=self._min_level,
        max_level=self._max_level,
        num_scales=self._num_scales,
        aspect_ratios=self._aspect_ratios,
        anchor_size=self._anchor_size)

    anchor_boxes = input_anchor(self._output_size)

    # Pad instances
    num_instances = tf.shape(boxes)[0]
    boxes = preprocess_ops.clip_or_pad_to_fixed_size(
        boxes, self._max_num_instances, 0.0)
    classes = preprocess_ops.clip_or_pad_to_fixed_size(
        classes, self._max_num_instances, -1)
    ages = preprocess_ops.clip_or_pad_to_fixed_size(
        ages, self._max_num_instances, -1)
    genders = preprocess_ops.clip_or_pad_to_fixed_size(
        genders, self._max_num_instances, -1)
    behaviors = preprocess_ops.clip_or_pad_to_fixed_size(
        behaviors, self._max_num_instances, 0)

    features = {
        'image': image,
        'anchor_boxes': anchor_boxes,
        'image_info': image_info,
        'source_id': source_id,
    }

    labels = {
        'boxes': boxes,
        'classes': classes,
        'ages': ages,
        'genders': genders,
        'behaviors': behaviors,
        'num_instances': num_instances,
    }

    return features, labels


def compute_distance_matrix(
    boxes: tf.Tensor,
    image_height: int,
    image_width: int,
    focal_length: Optional[float] = None,
    average_person_height: float = 1.7
) -> tf.Tensor:
  """Compute approximate inter-person distance matrix.

  Uses the relative size of bounding boxes to estimate depth and compute
  distances between persons.

  Args:
    boxes: Bounding boxes with shape [num_boxes, 4] in [ymin, xmin, ymax, xmax]
           format (normalized coordinates).
    image_height: Image height in pixels.
    image_width: Image width in pixels.
    focal_length: Camera focal length (optional, for metric distance).
    average_person_height: Average person height in meters.

  Returns:
    Distance matrix with shape [num_boxes, num_boxes].
  """
  # Convert normalized boxes to pixel coordinates
  ymin = boxes[:, 0] * image_height
  xmin = boxes[:, 1] * image_width
  ymax = boxes[:, 2] * image_height
  xmax = boxes[:, 3] * image_width

  # Calculate box centers
  center_x = (xmin + xmax) / 2
  center_y = (ymin + ymax) / 2

  # Calculate box heights (proxy for depth)
  box_heights = ymax - ymin

  # Estimate depth based on box height (larger box = closer)
  # Using pinhole camera model: depth = focal_length * real_height / pixel_height
  if focal_length is not None:
    depths = focal_length * average_person_height / (box_heights + 1e-6)
  else:
    # Use normalized inverse height as depth proxy
    depths = 1.0 / (box_heights / image_height + 0.1)

  # Convert 2D positions to 3D (assuming ground plane)
  # X = (center_x - image_width/2) * depth / focal_length
  # Z = depth
  num_boxes = tf.shape(boxes)[0]

  # Compute pairwise distances
  pos_3d = tf.stack([center_x, center_y, depths], axis=-1)  # [num_boxes, 3]

  # Expand for broadcasting
  pos_i = tf.expand_dims(pos_3d, 1)  # [num_boxes, 1, 3]
  pos_j = tf.expand_dims(pos_3d, 0)  # [1, num_boxes, 3]

  # Euclidean distance
  diff = pos_i - pos_j
  distances = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1) + 1e-8)

  return distances
