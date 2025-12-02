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

"""Crowd Analysis Model for Urban Space Vision Analysis.

This module implements a multi-task learning model for comprehensive
crowd analysis in urban environments. The model performs:
- Person detection
- Age estimation
- Gender classification
- Behavior recognition
- Inter-person distance estimation

Architecture:
  Backbone (ResNet/EfficientNet) -> FPN Decoder -> Multiple Task Heads
"""

from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import tensorflow as tf

from official.vision.beta.modeling import factory as model_factory
from official.vision.beta.modeling.layers import detection_generator as detection_generator_lib
from official.vision.beta.modeling.layers import roi_aligner
from official.vision.beta.projects.crowd_analysis.modeling.heads import crowd_analysis_heads

layers = tf.keras.layers


@tf.keras.utils.register_keras_serializable(package='Vision')
class CrowdAnalysisModel(tf.keras.Model):
  """Multi-task crowd analysis model.

  This model combines detection with attribute prediction for comprehensive
  crowd analysis in urban spaces.

  Attributes:
    backbone: Feature extraction backbone network.
    decoder: Feature pyramid network decoder.
    detection_head: Person detection head.
    age_head: Age estimation head.
    gender_head: Gender classification head.
    behavior_head: Behavior recognition head.
    distance_head: Distance estimation head.
  """

  def __init__(
      self,
      backbone: tf.keras.Model,
      decoder: tf.keras.Model,
      detection_head: tf.keras.layers.Layer,
      detection_generator: tf.keras.layers.Layer,
      roi_pool_size: Tuple[int, int] = (7, 7),
      age_head: Optional[tf.keras.layers.Layer] = None,
      gender_head: Optional[tf.keras.layers.Layer] = None,
      behavior_head: Optional[tf.keras.layers.Layer] = None,
      distance_head: Optional[tf.keras.layers.Layer] = None,
      density_head: Optional[tf.keras.layers.Layer] = None,
      min_level: int = 3,
      max_level: int = 7,
      num_scales: int = 3,
      aspect_ratios: List[float] = None,
      anchor_size: float = 4.0,
      **kwargs):
    """Initializes the CrowdAnalysisModel.

    Args:
      backbone: Feature extraction backbone.
      decoder: Feature pyramid network decoder.
      detection_head: Person detection head.
      detection_generator: Post-processing detection generator.
      roi_pool_size: Size of ROI pooling output.
      age_head: Optional age estimation head.
      gender_head: Optional gender classification head.
      behavior_head: Optional behavior recognition head.
      distance_head: Optional distance estimation head.
      density_head: Optional crowd density estimation head.
      min_level: Minimum FPN level.
      max_level: Maximum FPN level.
      num_scales: Number of anchor scales.
      aspect_ratios: List of anchor aspect ratios.
      anchor_size: Base anchor size.
      **kwargs: Additional arguments for Model.
    """
    super().__init__(**kwargs)
    self._backbone = backbone
    self._decoder = decoder
    self._detection_head = detection_head
    self._detection_generator = detection_generator
    self._roi_pool_size = roi_pool_size
    self._age_head = age_head
    self._gender_head = gender_head
    self._behavior_head = behavior_head
    self._distance_head = distance_head
    self._density_head = density_head
    self._min_level = min_level
    self._max_level = max_level
    self._num_scales = num_scales
    self._aspect_ratios = aspect_ratios or [0.5, 1.0, 2.0]
    self._anchor_size = anchor_size

    # ROI Aligner for extracting features from detected regions
    self._roi_aligner = roi_aligner.MultilevelROIAligner(
        crop_size=roi_pool_size[0],
        sample_offset=0.5)

  @property
  def backbone(self) -> tf.keras.Model:
    return self._backbone

  @property
  def decoder(self) -> tf.keras.Model:
    return self._decoder

  @property
  def detection_head(self) -> tf.keras.layers.Layer:
    return self._detection_head

  @property
  def checkpoint_items(self) -> Dict[str, Any]:
    """Returns a dictionary of items to checkpoint."""
    items = {
        'backbone': self.backbone,
        'decoder': self.decoder,
        'detection_head': self.detection_head,
    }
    if self._age_head is not None:
      items['age_head'] = self._age_head
    if self._gender_head is not None:
      items['gender_head'] = self._gender_head
    if self._behavior_head is not None:
      items['behavior_head'] = self._behavior_head
    if self._distance_head is not None:
      items['distance_head'] = self._distance_head
    if self._density_head is not None:
      items['density_head'] = self._density_head
    return items

  def call(
      self,
      images: tf.Tensor,
      image_shape: Optional[tf.Tensor] = None,
      anchor_boxes: Optional[Dict[str, tf.Tensor]] = None,
      training: bool = False
  ) -> Dict[str, Any]:
    """Forward pass of the crowd analysis model.

    Args:
      images: Input images with shape [batch, height, width, channels].
      image_shape: Original image shapes for detection generation.
      anchor_boxes: Pre-computed anchor boxes.
      training: Whether in training mode.

    Returns:
      Dictionary containing:
        - 'cls_outputs': Classification outputs for detection.
        - 'box_outputs': Box regression outputs.
        - 'detections': Post-processed detections (inference only).
        - 'age_outputs': Age predictions per detection.
        - 'gender_outputs': Gender predictions per detection.
        - 'behavior_outputs': Behavior predictions per detection.
        - 'distance_outputs': Distance matrix and position predictions.
        - 'density_map': Crowd density map (if density_head is present).
    """
    outputs = {}

    # Extract backbone features
    backbone_features = self._backbone(images, training=training)

    # Apply FPN decoder
    decoder_features = self._decoder(backbone_features, training=training)

    # Detection outputs
    cls_outputs, box_outputs = self._detection_head(
        decoder_features, training=training)
    outputs['cls_outputs'] = cls_outputs
    outputs['box_outputs'] = box_outputs

    # Generate detections during inference
    if not training:
      if image_shape is None:
        image_shape = tf.shape(images)[1:3]
      if anchor_boxes is None:
        anchor_boxes = self._generate_anchor_boxes(
            tf.shape(images)[1], tf.shape(images)[2])

      detections = self._detection_generator(
          box_outputs, cls_outputs, anchor_boxes, image_shape)
      outputs['detections'] = detections

      # Get detected boxes for attribute prediction
      detected_boxes = detections['detection_boxes']
      num_detections = detections['num_detections']
    else:
      # During training, use ground truth boxes for attribute heads
      # This will be handled by the task during training
      detected_boxes = None
      num_detections = None

    # Attribute predictions (during inference or when boxes are provided)
    if not training and detected_boxes is not None:
      # Extract ROI features for attribute prediction
      roi_features = self._extract_roi_features(
          decoder_features, detected_boxes)

      # Age estimation
      if self._age_head is not None:
        age_outputs = self._age_head(roi_features, training=training)
        outputs['age_outputs'] = age_outputs

      # Gender classification
      if self._gender_head is not None:
        gender_outputs = self._gender_head(roi_features, training=training)
        outputs['gender_outputs'] = gender_outputs

      # Behavior recognition
      if self._behavior_head is not None:
        behavior_outputs = self._behavior_head(roi_features, training=training)
        outputs['behavior_outputs'] = behavior_outputs

      # Distance estimation
      if self._distance_head is not None:
        distance_outputs = self._distance_head(
            roi_features, boxes=detected_boxes, training=training)
        outputs['distance_outputs'] = distance_outputs

    # Crowd density estimation (uses full feature map)
    if self._density_head is not None:
      density_map = self._density_head(decoder_features, training=training)
      outputs['density_map'] = density_map

    return outputs

  def _extract_roi_features(
      self,
      features: Dict[str, tf.Tensor],
      boxes: tf.Tensor
  ) -> tf.Tensor:
    """Extract ROI-aligned features for detected persons.

    Args:
      features: Multi-scale feature dictionary from FPN.
      boxes: Detection boxes with shape [batch, num_boxes, 4].

    Returns:
      ROI-pooled features with shape [batch, num_boxes, h, w, c].
    """
    # Use multilevel ROI aligner
    roi_features = self._roi_aligner(features, boxes)
    return roi_features

  def _generate_anchor_boxes(
      self,
      height: int,
      width: int
  ) -> Dict[str, tf.Tensor]:
    """Generate anchor boxes for all FPN levels.

    Args:
      height: Input image height.
      width: Input image width.

    Returns:
      Dictionary of anchor boxes per FPN level.
    """
    anchor_boxes = {}
    for level in range(self._min_level, self._max_level + 1):
      stride = 2 ** level
      feat_height = height // stride
      feat_width = width // stride

      # Generate grid of anchor centers
      y_centers = (tf.range(feat_height, dtype=tf.float32) + 0.5) * stride
      x_centers = (tf.range(feat_width, dtype=tf.float32) + 0.5) * stride

      # Create meshgrid
      x_centers, y_centers = tf.meshgrid(x_centers, y_centers)

      # Generate anchors for each scale and aspect ratio
      level_anchors = []
      for scale_idx in range(self._num_scales):
        for aspect_ratio in self._aspect_ratios:
          scale = 2 ** (scale_idx / self._num_scales)
          anchor_size = self._anchor_size * stride * scale

          # Calculate anchor dimensions
          anchor_height = anchor_size / tf.sqrt(aspect_ratio)
          anchor_width = anchor_size * tf.sqrt(aspect_ratio)

          # Create anchors [y_min, x_min, y_max, x_max]
          y_min = y_centers - anchor_height / 2
          x_min = x_centers - anchor_width / 2
          y_max = y_centers + anchor_height / 2
          x_max = x_centers + anchor_width / 2

          anchors = tf.stack([y_min, x_min, y_max, x_max], axis=-1)
          level_anchors.append(anchors)

      # Stack all anchors for this level
      level_anchors = tf.stack(level_anchors, axis=-2)
      level_anchors = tf.reshape(
          level_anchors,
          [feat_height * feat_width * self._num_scales * len(self._aspect_ratios), 4])
      anchor_boxes[str(level)] = level_anchors

    return anchor_boxes

  def predict_attributes(
      self,
      images: tf.Tensor,
      boxes: tf.Tensor
  ) -> Dict[str, tf.Tensor]:
    """Predict attributes for given bounding boxes.

    This method is useful when boxes are provided externally (e.g., from
    a tracking system) and we only need attribute predictions.

    Args:
      images: Input images.
      boxes: Bounding boxes with shape [batch, num_boxes, 4].

    Returns:
      Dictionary of attribute predictions.
    """
    # Extract features
    backbone_features = self._backbone(images, training=False)
    decoder_features = self._decoder(backbone_features, training=False)

    # Extract ROI features
    roi_features = self._extract_roi_features(decoder_features, boxes)

    outputs = {}

    if self._age_head is not None:
      outputs['age'] = self._age_head(roi_features, training=False)

    if self._gender_head is not None:
      outputs['gender'] = self._gender_head(roi_features, training=False)

    if self._behavior_head is not None:
      outputs['behavior'] = self._behavior_head(roi_features, training=False)

    if self._distance_head is not None:
      outputs['distance'] = self._distance_head(
          roi_features, boxes=boxes, training=False)

    return outputs

  def get_config(self) -> Dict[str, Any]:
    config = {
        'roi_pool_size': self._roi_pool_size,
        'min_level': self._min_level,
        'max_level': self._max_level,
        'num_scales': self._num_scales,
        'aspect_ratios': self._aspect_ratios,
        'anchor_size': self._anchor_size,
    }
    return config


def build_crowd_analysis_model(
    input_specs: tf.keras.layers.InputSpec,
    model_config,
    l2_regularizer: Optional[tf.keras.regularizers.Regularizer] = None
) -> CrowdAnalysisModel:
  """Builds a CrowdAnalysisModel from configuration.

  Args:
    input_specs: Input specifications.
    model_config: Model configuration object.
    l2_regularizer: L2 regularizer for model weights.

  Returns:
    CrowdAnalysisModel instance.
  """
  # Build backbone
  backbone = model_factory.build_backbone(
      input_specs=input_specs,
      backbone_config=model_config.backbone,
      norm_activation_config=model_config.norm_activation,
      l2_regularizer=l2_regularizer)

  # Build decoder
  decoder = model_factory.build_decoder(
      input_specs=backbone.output_specs,
      model_config=model_config,
      l2_regularizer=l2_regularizer)

  # Build detection head
  detection_head = model_factory.build_retinanet_head(
      num_classes=model_config.num_classes,
      num_anchors_per_location=(
          model_config.anchor.num_scales * len(model_config.anchor.aspect_ratios)),
      num_convs=model_config.detection_head.num_convs,
      num_filters=model_config.detection_head.num_filters,
      use_separable_conv=model_config.detection_head.use_separable_conv,
      min_level=model_config.min_level,
      max_level=model_config.max_level,
      norm_activation=model_config.norm_activation,
      l2_regularizer=l2_regularizer)

  # Build detection generator
  detection_generator = detection_generator_lib.MultilevelDetectionGenerator(
      pre_nms_top_k=model_config.detection_generator.pre_nms_top_k,
      pre_nms_score_threshold=model_config.detection_generator.pre_nms_score_threshold,
      nms_iou_threshold=model_config.detection_generator.nms_iou_threshold,
      max_num_detections=model_config.detection_generator.max_num_detections,
      use_batched_nms=model_config.detection_generator.use_batched_nms)

  # Build age estimation head
  age_head = crowd_analysis_heads.AgeEstimationHead(
      num_convs=model_config.age_head.num_convs,
      num_filters=model_config.age_head.num_filters,
      num_age_groups=model_config.age_head.num_age_groups,
      predict_exact_age=model_config.age_head.predict_exact_age,
      age_range=model_config.age_head.age_range,
      kernel_regularizer=l2_regularizer,
      name='age_head')

  # Build gender classification head
  gender_head = crowd_analysis_heads.GenderClassificationHead(
      num_convs=model_config.gender_head.num_convs,
      num_filters=model_config.gender_head.num_filters,
      num_classes=model_config.gender_head.num_classes,
      kernel_regularizer=l2_regularizer,
      name='gender_head')

  # Build behavior recognition head
  behavior_head = crowd_analysis_heads.BehaviorRecognitionHead(
      num_convs=model_config.behavior_head.num_convs,
      num_filters=model_config.behavior_head.num_filters,
      num_behaviors=model_config.behavior_head.num_behaviors,
      multi_label=model_config.behavior_head.multi_label,
      kernel_regularizer=l2_regularizer,
      name='behavior_head')

  # Build distance estimation head
  distance_head = crowd_analysis_heads.DistanceEstimationHead(
      num_convs=model_config.distance_head.num_convs,
      num_filters=model_config.distance_head.num_filters,
      distance_method=model_config.distance_head.distance_method,
      max_distance=model_config.distance_head.max_distance,
      num_distance_bins=model_config.distance_head.num_distance_bins,
      use_depth_estimation=model_config.distance_head.use_depth_estimation,
      kernel_regularizer=l2_regularizer,
      name='distance_head')

  # Build crowd density head (optional)
  density_head = crowd_analysis_heads.CrowdDensityHead(
      num_convs=4,
      num_filters=256,
      kernel_regularizer=l2_regularizer,
      name='density_head')

  model = CrowdAnalysisModel(
      backbone=backbone,
      decoder=decoder,
      detection_head=detection_head,
      detection_generator=detection_generator,
      roi_pool_size=model_config.roi_size,
      age_head=age_head,
      gender_head=gender_head,
      behavior_head=behavior_head,
      distance_head=distance_head,
      density_head=density_head,
      min_level=model_config.min_level,
      max_level=model_config.max_level,
      num_scales=model_config.anchor.num_scales,
      aspect_ratios=model_config.anchor.aspect_ratios,
      anchor_size=model_config.anchor.anchor_size)

  return model
