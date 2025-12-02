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

"""Crowd Analysis configuration definition.

This module defines configurations for urban crowd analysis tasks including:
- Person detection
- Age estimation
- Gender classification
- Behavior recognition
- Inter-person distance estimation
"""

import dataclasses
from typing import List, Optional, Tuple

from official.core import config_definitions as cfg
from official.core import exp_factory
from official.modeling import hyperparams
from official.vision.beta.configs import backbones
from official.vision.beta.configs import common
from official.vision.beta.configs import decoders


# Behavior categories for urban crowd analysis
BEHAVIOR_CATEGORIES = [
    'standing',
    'walking',
    'running',
    'sitting',
    'lying_down',
    'talking',
    'using_phone',
    'carrying_object',
    'pushing_cart',
    'cycling',
    'gathering',
    'queuing',
    'crossing_street',
    'waiting',
    'other'
]

# Age group categories
AGE_GROUPS = [
    'child',      # 0-12
    'teenager',   # 13-19
    'young_adult', # 20-35
    'middle_aged', # 36-55
    'senior'      # 56+
]

# Gender categories
GENDER_CATEGORIES = [
    'male',
    'female'
]


@dataclasses.dataclass
class TfExampleDecoder(hyperparams.Config):
  """TFRecord decoder config."""
  regenerate_source_id: bool = False


@dataclasses.dataclass
class DataDecoder(hyperparams.OneOfConfig):
  """Data decoder configuration."""
  type: Optional[str] = 'simple_decoder'
  simple_decoder: TfExampleDecoder = dataclasses.field(
      default_factory=TfExampleDecoder)


@dataclasses.dataclass
class Parser(hyperparams.Config):
  """Parser configuration for crowd analysis data."""
  num_channels: int = 3
  match_threshold: float = 0.5
  unmatched_threshold: float = 0.5
  aug_rand_hflip: bool = True
  aug_rand_vflip: bool = False
  aug_scale_min: float = 0.8
  aug_scale_max: float = 1.2
  aug_rand_brightness: bool = True
  aug_rand_contrast: bool = True
  aug_rand_saturation: bool = True
  skip_crowd_during_training: bool = True
  max_num_instances: int = 200


@dataclasses.dataclass
class DataConfig(cfg.DataConfig):
  """Input config for training crowd analysis models."""
  input_path: str = ''
  global_batch_size: int = 32
  is_training: bool = False
  dtype: str = 'float32'
  decoder: DataDecoder = dataclasses.field(default_factory=DataDecoder)
  parser: Parser = dataclasses.field(default_factory=Parser)
  shuffle_buffer_size: int = 10000
  file_type: str = 'tfrecord'
  # Whether to include distance matrix in labels
  include_distance_matrix: bool = True
  # Camera calibration file for distance estimation
  camera_calibration_file: Optional[str] = None


@dataclasses.dataclass
class Anchor(hyperparams.Config):
  """Anchor configuration for person detection."""
  num_scales: int = 3
  aspect_ratios: List[float] = dataclasses.field(
      default_factory=lambda: [0.5, 1.0, 2.0])
  anchor_size: float = 4.0


@dataclasses.dataclass
class DetectionLosses(hyperparams.Config):
  """Detection loss configuration."""
  focal_loss_alpha: float = 0.25
  focal_loss_gamma: float = 1.5
  huber_loss_delta: float = 0.1
  box_loss_weight: float = 50.0
  l2_weight_decay: float = 0.0001


@dataclasses.dataclass
class AttributeLosses(hyperparams.Config):
  """Attribute prediction loss configuration."""
  age_loss_weight: float = 1.0
  gender_loss_weight: float = 1.0
  behavior_loss_weight: float = 1.0
  distance_loss_weight: float = 0.5
  # Whether to use soft labels for age estimation
  use_soft_age_labels: bool = True
  # Label smoothing for classification tasks
  label_smoothing: float = 0.1


@dataclasses.dataclass
class Losses(hyperparams.Config):
  """Combined loss configuration."""
  detection: DetectionLosses = dataclasses.field(
      default_factory=DetectionLosses)
  attributes: AttributeLosses = dataclasses.field(
      default_factory=AttributeLosses)


@dataclasses.dataclass
class DetectionHead(hyperparams.Config):
  """Detection head configuration."""
  num_convs: int = 4
  num_filters: int = 256
  use_separable_conv: bool = False


@dataclasses.dataclass
class AgeHead(hyperparams.Config):
  """Age estimation head configuration."""
  num_convs: int = 2
  num_filters: int = 128
  num_age_groups: int = 5
  # Whether to predict exact age (regression) or age groups (classification)
  predict_exact_age: bool = False
  # Age range for regression (min, max)
  age_range: Tuple[int, int] = (0, 100)


@dataclasses.dataclass
class GenderHead(hyperparams.Config):
  """Gender classification head configuration."""
  num_convs: int = 2
  num_filters: int = 128
  num_classes: int = 2


@dataclasses.dataclass
class BehaviorHead(hyperparams.Config):
  """Behavior recognition head configuration."""
  num_convs: int = 3
  num_filters: int = 256
  num_behaviors: int = 15
  # Whether to use multi-label classification (person can have multiple behaviors)
  multi_label: bool = True
  # Temporal context window for behavior recognition (in frames)
  temporal_window: int = 1


@dataclasses.dataclass
class DistanceHead(hyperparams.Config):
  """Distance estimation head configuration."""
  num_convs: int = 2
  num_filters: int = 128
  # Method: 'pixel' for pixel-space, 'metric' for real-world distance
  distance_method: str = 'metric'
  # Maximum distance to consider (in meters for metric, pixels for pixel)
  max_distance: float = 50.0
  # Whether to use depth estimation for better distance calculation
  use_depth_estimation: bool = False
  # Number of bins for distance discretization (if using classification)
  num_distance_bins: int = 50


@dataclasses.dataclass
class DetectionGenerator(hyperparams.Config):
  """Detection generator configuration for post-processing."""
  pre_nms_top_k: int = 5000
  pre_nms_score_threshold: float = 0.05
  nms_iou_threshold: float = 0.5
  max_num_detections: int = 200
  use_batched_nms: bool = True


@dataclasses.dataclass
class CrowdAnalysisModel(hyperparams.Config):
  """Crowd analysis model configuration."""
  num_classes: int = 1  # Person class only for detection
  input_size: List[int] = dataclasses.field(
      default_factory=lambda: [640, 640, 3])
  min_level: int = 3
  max_level: int = 7
  anchor: Anchor = dataclasses.field(default_factory=Anchor)
  backbone: backbones.Backbone = dataclasses.field(
      default_factory=lambda: backbones.Backbone(
          type='resnet', resnet=backbones.ResNet(model_id=50)))
  decoder: decoders.Decoder = dataclasses.field(
      default_factory=lambda: decoders.Decoder(
          type='fpn', fpn=decoders.FPN()))
  detection_head: DetectionHead = dataclasses.field(
      default_factory=DetectionHead)
  age_head: AgeHead = dataclasses.field(default_factory=AgeHead)
  gender_head: GenderHead = dataclasses.field(default_factory=GenderHead)
  behavior_head: BehaviorHead = dataclasses.field(default_factory=BehaviorHead)
  distance_head: DistanceHead = dataclasses.field(default_factory=DistanceHead)
  detection_generator: DetectionGenerator = dataclasses.field(
      default_factory=DetectionGenerator)
  norm_activation: common.NormActivation = dataclasses.field(
      default_factory=common.NormActivation)
  # Whether to share backbone features among all heads
  share_backbone_features: bool = True
  # ROI pooling size for attribute heads
  roi_size: Tuple[int, int] = (7, 7)


@dataclasses.dataclass
class CrowdAnalysisTask(cfg.TaskConfig):
  """Crowd analysis task configuration."""
  model: CrowdAnalysisModel = dataclasses.field(
      default_factory=CrowdAnalysisModel)
  train_data: DataConfig = dataclasses.field(
      default_factory=lambda: DataConfig(is_training=True))
  validation_data: DataConfig = dataclasses.field(
      default_factory=lambda: DataConfig(is_training=False))
  losses: Losses = dataclasses.field(default_factory=Losses)
  init_checkpoint: Optional[str] = None
  init_checkpoint_modules: str = 'backbone'  # 'all', 'backbone', or 'detection'
  annotation_file: Optional[str] = None
  per_category_metrics: bool = False
  # Evaluation settings
  eval_detection: bool = True
  eval_age: bool = True
  eval_gender: bool = True
  eval_behavior: bool = True
  eval_distance: bool = True


@exp_factory.register_config_factory('crowd_analysis')
def crowd_analysis() -> cfg.ExperimentConfig:
  """Crowd analysis general config."""
  return cfg.ExperimentConfig(
      task=CrowdAnalysisTask(),
      restrictions=[
          'task.train_data.is_training != None',
          'task.validation_data.is_training != None'
      ])


@exp_factory.register_config_factory('crowd_analysis_resnet50_fpn')
def crowd_analysis_resnet50_fpn() -> cfg.ExperimentConfig:
  """Crowd analysis with ResNet50 + FPN backbone."""
  config = cfg.ExperimentConfig(
      task=CrowdAnalysisTask(
          model=CrowdAnalysisModel(
              backbone=backbones.Backbone(
                  type='resnet',
                  resnet=backbones.ResNet(model_id=50)),
              decoder=decoders.Decoder(
                  type='fpn',
                  fpn=decoders.FPN(num_filters=256))),
          losses=Losses(
              detection=DetectionLosses(l2_weight_decay=0.0001),
              attributes=AttributeLosses())),
      restrictions=[
          'task.train_data.is_training != None',
          'task.validation_data.is_training != None'
      ])
  return config


@exp_factory.register_config_factory('crowd_analysis_efficientnet_fpn')
def crowd_analysis_efficientnet_fpn() -> cfg.ExperimentConfig:
  """Crowd analysis with EfficientNet + FPN backbone for mobile deployment."""
  config = cfg.ExperimentConfig(
      task=CrowdAnalysisTask(
          model=CrowdAnalysisModel(
              input_size=[512, 512, 3],
              backbone=backbones.Backbone(
                  type='efficientnet',
                  efficientnet=backbones.EfficientNet(model_id='b0')),
              decoder=decoders.Decoder(
                  type='fpn',
                  fpn=decoders.FPN(num_filters=128)),
              detection_head=DetectionHead(num_filters=128),
              age_head=AgeHead(num_filters=64),
              gender_head=GenderHead(num_filters=64),
              behavior_head=BehaviorHead(num_filters=128),
              distance_head=DistanceHead(num_filters=64)),
          losses=Losses(
              detection=DetectionLosses(l2_weight_decay=0.00001),
              attributes=AttributeLosses())),
      restrictions=[
          'task.train_data.is_training != None',
          'task.validation_data.is_training != None'
      ])
  return config
