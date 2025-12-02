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

"""Crowd analysis prediction heads.

This module contains specialized prediction heads for crowd analysis:
- AgeEstimationHead: Predicts age groups or exact age
- GenderClassificationHead: Predicts gender
- BehaviorRecognitionHead: Predicts behavior categories
- DistanceEstimationHead: Estimates inter-person distances
"""

from typing import List, Optional, Tuple

import tensorflow as tf

layers = tf.keras.layers


@tf.keras.utils.register_keras_serializable(package='Vision')
class AgeEstimationHead(tf.keras.layers.Layer):
  """Age estimation head for crowd analysis.

  This head takes ROI-pooled features and predicts age information,
  either as discrete age groups or continuous age values.
  """

  def __init__(
      self,
      num_convs: int = 2,
      num_filters: int = 128,
      num_age_groups: int = 5,
      predict_exact_age: bool = False,
      age_range: Tuple[int, int] = (0, 100),
      use_batch_norm: bool = True,
      activation: str = 'relu',
      kernel_regularizer: Optional[tf.keras.regularizers.Regularizer] = None,
      **kwargs):
    """Initializes the AgeEstimationHead.

    Args:
      num_convs: Number of convolutional layers.
      num_filters: Number of filters in conv layers.
      num_age_groups: Number of age groups for classification.
      predict_exact_age: Whether to predict exact age (regression).
      age_range: Tuple of (min_age, max_age) for regression.
      use_batch_norm: Whether to use batch normalization.
      activation: Activation function name.
      kernel_regularizer: Regularizer for kernel weights.
      **kwargs: Additional arguments for Layer.
    """
    super().__init__(**kwargs)
    self._num_convs = num_convs
    self._num_filters = num_filters
    self._num_age_groups = num_age_groups
    self._predict_exact_age = predict_exact_age
    self._age_range = age_range
    self._use_batch_norm = use_batch_norm
    self._activation = activation
    self._kernel_regularizer = kernel_regularizer

    self._convs = []
    self._norms = []

    for i in range(num_convs):
      self._convs.append(
          layers.Conv2D(
              num_filters,
              kernel_size=3,
              padding='same',
              kernel_regularizer=kernel_regularizer,
              name=f'age_conv_{i}'))
      if use_batch_norm:
        self._norms.append(
            layers.BatchNormalization(name=f'age_bn_{i}'))

    self._activation_layer = layers.Activation(activation)
    self._global_pool = layers.GlobalAveragePooling2D()
    self._flatten = layers.Flatten()

    if predict_exact_age:
      # Regression head for exact age prediction
      self._age_fc = layers.Dense(
          256,
          activation='relu',
          kernel_regularizer=kernel_regularizer,
          name='age_fc')
      self._age_output = layers.Dense(
          1,
          activation='sigmoid',  # Output in [0, 1], scale to age range
          kernel_regularizer=kernel_regularizer,
          name='age_output')
    else:
      # Classification head for age groups
      self._age_fc = layers.Dense(
          256,
          activation='relu',
          kernel_regularizer=kernel_regularizer,
          name='age_fc')
      self._age_output = layers.Dense(
          num_age_groups,
          activation='softmax',
          kernel_regularizer=kernel_regularizer,
          name='age_output')

  def call(self, features: tf.Tensor, training: bool = False) -> tf.Tensor:
    """Forward pass of the age estimation head.

    Args:
      features: ROI-pooled features with shape [batch, num_rois, h, w, c]
                or [batch * num_rois, h, w, c].
      training: Whether in training mode.

    Returns:
      Age predictions with shape [batch, num_rois, num_age_groups] for
      classification or [batch, num_rois, 1] for regression.
    """
    input_shape = tf.shape(features)
    is_batched_rois = len(features.shape) == 5

    if is_batched_rois:
      batch_size = input_shape[0]
      num_rois = input_shape[1]
      # Reshape to [batch * num_rois, h, w, c]
      features = tf.reshape(
          features,
          [batch_size * num_rois, input_shape[2], input_shape[3], input_shape[4]])
    else:
      batch_size = None
      num_rois = None

    x = features
    for i in range(self._num_convs):
      x = self._convs[i](x)
      if self._use_batch_norm:
        x = self._norms[i](x, training=training)
      x = self._activation_layer(x)

    x = self._global_pool(x)
    x = self._age_fc(x)
    age_output = self._age_output(x)

    if self._predict_exact_age:
      # Scale output to age range
      min_age, max_age = self._age_range
      age_output = age_output * (max_age - min_age) + min_age

    if is_batched_rois and batch_size is not None:
      output_dim = 1 if self._predict_exact_age else self._num_age_groups
      age_output = tf.reshape(age_output, [batch_size, num_rois, output_dim])

    return age_output

  def get_config(self):
    config = super().get_config()
    config.update({
        'num_convs': self._num_convs,
        'num_filters': self._num_filters,
        'num_age_groups': self._num_age_groups,
        'predict_exact_age': self._predict_exact_age,
        'age_range': self._age_range,
        'use_batch_norm': self._use_batch_norm,
        'activation': self._activation,
    })
    return config


@tf.keras.utils.register_keras_serializable(package='Vision')
class GenderClassificationHead(tf.keras.layers.Layer):
  """Gender classification head for crowd analysis.

  This head predicts gender (male/female) from ROI-pooled features.
  """

  def __init__(
      self,
      num_convs: int = 2,
      num_filters: int = 128,
      num_classes: int = 2,
      use_batch_norm: bool = True,
      activation: str = 'relu',
      kernel_regularizer: Optional[tf.keras.regularizers.Regularizer] = None,
      **kwargs):
    """Initializes the GenderClassificationHead.

    Args:
      num_convs: Number of convolutional layers.
      num_filters: Number of filters in conv layers.
      num_classes: Number of gender classes.
      use_batch_norm: Whether to use batch normalization.
      activation: Activation function name.
      kernel_regularizer: Regularizer for kernel weights.
      **kwargs: Additional arguments for Layer.
    """
    super().__init__(**kwargs)
    self._num_convs = num_convs
    self._num_filters = num_filters
    self._num_classes = num_classes
    self._use_batch_norm = use_batch_norm
    self._activation = activation
    self._kernel_regularizer = kernel_regularizer

    self._convs = []
    self._norms = []

    for i in range(num_convs):
      self._convs.append(
          layers.Conv2D(
              num_filters,
              kernel_size=3,
              padding='same',
              kernel_regularizer=kernel_regularizer,
              name=f'gender_conv_{i}'))
      if use_batch_norm:
        self._norms.append(
            layers.BatchNormalization(name=f'gender_bn_{i}'))

    self._activation_layer = layers.Activation(activation)
    self._global_pool = layers.GlobalAveragePooling2D()
    self._gender_fc = layers.Dense(
        128,
        activation='relu',
        kernel_regularizer=kernel_regularizer,
        name='gender_fc')
    self._dropout = layers.Dropout(0.5)
    self._gender_output = layers.Dense(
        num_classes,
        activation='softmax',
        kernel_regularizer=kernel_regularizer,
        name='gender_output')

  def call(self, features: tf.Tensor, training: bool = False) -> tf.Tensor:
    """Forward pass of the gender classification head.

    Args:
      features: ROI-pooled features.
      training: Whether in training mode.

    Returns:
      Gender predictions with shape [batch, num_rois, num_classes].
    """
    input_shape = tf.shape(features)
    is_batched_rois = len(features.shape) == 5

    if is_batched_rois:
      batch_size = input_shape[0]
      num_rois = input_shape[1]
      features = tf.reshape(
          features,
          [batch_size * num_rois, input_shape[2], input_shape[3], input_shape[4]])
    else:
      batch_size = None
      num_rois = None

    x = features
    for i in range(self._num_convs):
      x = self._convs[i](x)
      if self._use_batch_norm:
        x = self._norms[i](x, training=training)
      x = self._activation_layer(x)

    x = self._global_pool(x)
    x = self._gender_fc(x)
    x = self._dropout(x, training=training)
    gender_output = self._gender_output(x)

    if is_batched_rois and batch_size is not None:
      gender_output = tf.reshape(
          gender_output, [batch_size, num_rois, self._num_classes])

    return gender_output

  def get_config(self):
    config = super().get_config()
    config.update({
        'num_convs': self._num_convs,
        'num_filters': self._num_filters,
        'num_classes': self._num_classes,
        'use_batch_norm': self._use_batch_norm,
        'activation': self._activation,
    })
    return config


@tf.keras.utils.register_keras_serializable(package='Vision')
class BehaviorRecognitionHead(tf.keras.layers.Layer):
  """Behavior recognition head for crowd analysis.

  This head predicts behavior categories (walking, standing, etc.)
  from ROI-pooled features. Supports both single-label and multi-label
  classification.
  """

  def __init__(
      self,
      num_convs: int = 3,
      num_filters: int = 256,
      num_behaviors: int = 15,
      multi_label: bool = True,
      use_batch_norm: bool = True,
      activation: str = 'relu',
      use_attention: bool = True,
      kernel_regularizer: Optional[tf.keras.regularizers.Regularizer] = None,
      **kwargs):
    """Initializes the BehaviorRecognitionHead.

    Args:
      num_convs: Number of convolutional layers.
      num_filters: Number of filters in conv layers.
      num_behaviors: Number of behavior categories.
      multi_label: Whether to use multi-label classification.
      use_batch_norm: Whether to use batch normalization.
      activation: Activation function name.
      use_attention: Whether to use self-attention mechanism.
      kernel_regularizer: Regularizer for kernel weights.
      **kwargs: Additional arguments for Layer.
    """
    super().__init__(**kwargs)
    self._num_convs = num_convs
    self._num_filters = num_filters
    self._num_behaviors = num_behaviors
    self._multi_label = multi_label
    self._use_batch_norm = use_batch_norm
    self._activation = activation
    self._use_attention = use_attention
    self._kernel_regularizer = kernel_regularizer

    self._convs = []
    self._norms = []

    for i in range(num_convs):
      self._convs.append(
          layers.Conv2D(
              num_filters,
              kernel_size=3,
              padding='same',
              kernel_regularizer=kernel_regularizer,
              name=f'behavior_conv_{i}'))
      if use_batch_norm:
        self._norms.append(
            layers.BatchNormalization(name=f'behavior_bn_{i}'))

    self._activation_layer = layers.Activation(activation)

    if use_attention:
      self._attention = layers.MultiHeadAttention(
          num_heads=4,
          key_dim=num_filters // 4,
          name='behavior_attention')
      self._attention_norm = layers.LayerNormalization(
          name='behavior_attention_norm')

    self._global_pool = layers.GlobalAveragePooling2D()
    self._behavior_fc1 = layers.Dense(
        512,
        activation='relu',
        kernel_regularizer=kernel_regularizer,
        name='behavior_fc1')
    self._dropout1 = layers.Dropout(0.5)
    self._behavior_fc2 = layers.Dense(
        256,
        activation='relu',
        kernel_regularizer=kernel_regularizer,
        name='behavior_fc2')
    self._dropout2 = layers.Dropout(0.3)

    # Output activation depends on classification type
    output_activation = 'sigmoid' if multi_label else 'softmax'
    self._behavior_output = layers.Dense(
        num_behaviors,
        activation=output_activation,
        kernel_regularizer=kernel_regularizer,
        name='behavior_output')

  def call(self, features: tf.Tensor, training: bool = False) -> tf.Tensor:
    """Forward pass of the behavior recognition head.

    Args:
      features: ROI-pooled features.
      training: Whether in training mode.

    Returns:
      Behavior predictions with shape [batch, num_rois, num_behaviors].
    """
    input_shape = tf.shape(features)
    is_batched_rois = len(features.shape) == 5

    if is_batched_rois:
      batch_size = input_shape[0]
      num_rois = input_shape[1]
      features = tf.reshape(
          features,
          [batch_size * num_rois, input_shape[2], input_shape[3], input_shape[4]])
    else:
      batch_size = None
      num_rois = None

    x = features
    for i in range(self._num_convs):
      x = self._convs[i](x)
      if self._use_batch_norm:
        x = self._norms[i](x, training=training)
      x = self._activation_layer(x)

    if self._use_attention:
      # Apply self-attention on spatial features
      shape = tf.shape(x)
      h, w = shape[1], shape[2]
      x_flat = tf.reshape(x, [-1, h * w, self._num_filters])
      attn_output = self._attention(x_flat, x_flat, training=training)
      x_flat = self._attention_norm(x_flat + attn_output)
      x = tf.reshape(x_flat, [-1, h, w, self._num_filters])

    x = self._global_pool(x)
    x = self._behavior_fc1(x)
    x = self._dropout1(x, training=training)
    x = self._behavior_fc2(x)
    x = self._dropout2(x, training=training)
    behavior_output = self._behavior_output(x)

    if is_batched_rois and batch_size is not None:
      behavior_output = tf.reshape(
          behavior_output, [batch_size, num_rois, self._num_behaviors])

    return behavior_output

  def get_config(self):
    config = super().get_config()
    config.update({
        'num_convs': self._num_convs,
        'num_filters': self._num_filters,
        'num_behaviors': self._num_behaviors,
        'multi_label': self._multi_label,
        'use_batch_norm': self._use_batch_norm,
        'activation': self._activation,
        'use_attention': self._use_attention,
    })
    return config


@tf.keras.utils.register_keras_serializable(package='Vision')
class DistanceEstimationHead(tf.keras.layers.Layer):
  """Distance estimation head for crowd analysis.

  This head estimates inter-person distances using either:
  - Pairwise distance matrix prediction
  - Per-person depth/position prediction for metric distance calculation
  """

  def __init__(
      self,
      num_convs: int = 2,
      num_filters: int = 128,
      distance_method: str = 'metric',
      max_distance: float = 50.0,
      num_distance_bins: int = 50,
      use_depth_estimation: bool = False,
      use_batch_norm: bool = True,
      activation: str = 'relu',
      kernel_regularizer: Optional[tf.keras.regularizers.Regularizer] = None,
      **kwargs):
    """Initializes the DistanceEstimationHead.

    Args:
      num_convs: Number of convolutional layers.
      num_filters: Number of filters in conv layers.
      distance_method: 'pixel' or 'metric'.
      max_distance: Maximum distance to predict.
      num_distance_bins: Number of bins for distance discretization.
      use_depth_estimation: Whether to use depth estimation.
      use_batch_norm: Whether to use batch normalization.
      activation: Activation function name.
      kernel_regularizer: Regularizer for kernel weights.
      **kwargs: Additional arguments for Layer.
    """
    super().__init__(**kwargs)
    self._num_convs = num_convs
    self._num_filters = num_filters
    self._distance_method = distance_method
    self._max_distance = max_distance
    self._num_distance_bins = num_distance_bins
    self._use_depth_estimation = use_depth_estimation
    self._use_batch_norm = use_batch_norm
    self._activation = activation
    self._kernel_regularizer = kernel_regularizer

    self._convs = []
    self._norms = []

    for i in range(num_convs):
      self._convs.append(
          layers.Conv2D(
              num_filters,
              kernel_size=3,
              padding='same',
              kernel_regularizer=kernel_regularizer,
              name=f'distance_conv_{i}'))
      if use_batch_norm:
        self._norms.append(
            layers.BatchNormalization(name=f'distance_bn_{i}'))

    self._activation_layer = layers.Activation(activation)
    self._global_pool = layers.GlobalAveragePooling2D()

    # Position prediction (x, y in image space)
    self._position_fc = layers.Dense(
        128,
        activation='relu',
        kernel_regularizer=kernel_regularizer,
        name='position_fc')
    self._position_output = layers.Dense(
        2,  # (x, y) position
        activation='sigmoid',  # Normalized to [0, 1]
        kernel_regularizer=kernel_regularizer,
        name='position_output')

    if use_depth_estimation:
      # Depth prediction for 3D distance calculation
      self._depth_fc = layers.Dense(
          128,
          activation='relu',
          kernel_regularizer=kernel_regularizer,
          name='depth_fc')
      self._depth_output = layers.Dense(
          1,
          activation='sigmoid',  # Normalized depth
          kernel_regularizer=kernel_regularizer,
          name='depth_output')

    # Person size/scale prediction (helps with distance estimation)
    self._scale_fc = layers.Dense(
        64,
        activation='relu',
        kernel_regularizer=kernel_regularizer,
        name='scale_fc')
    self._scale_output = layers.Dense(
        1,
        activation='sigmoid',
        kernel_regularizer=kernel_regularizer,
        name='scale_output')

  def call(
      self,
      features: tf.Tensor,
      boxes: Optional[tf.Tensor] = None,
      training: bool = False
  ) -> dict:
    """Forward pass of the distance estimation head.

    Args:
      features: ROI-pooled features.
      boxes: Optional bounding boxes for additional context.
      training: Whether in training mode.

    Returns:
      Dictionary containing:
        - 'positions': Predicted positions [batch, num_rois, 2]
        - 'depths': Predicted depths [batch, num_rois, 1] (if use_depth)
        - 'scales': Predicted scales [batch, num_rois, 1]
        - 'distance_matrix': Pairwise distances [batch, num_rois, num_rois]
    """
    input_shape = tf.shape(features)
    is_batched_rois = len(features.shape) == 5

    if is_batched_rois:
      batch_size = input_shape[0]
      num_rois = input_shape[1]
      features = tf.reshape(
          features,
          [batch_size * num_rois, input_shape[2], input_shape[3], input_shape[4]])
    else:
      batch_size = tf.shape(features)[0]
      num_rois = 1

    x = features
    for i in range(self._num_convs):
      x = self._convs[i](x)
      if self._use_batch_norm:
        x = self._norms[i](x, training=training)
      x = self._activation_layer(x)

    x = self._global_pool(x)

    # Predict positions
    pos_features = self._position_fc(x)
    positions = self._position_output(pos_features)

    # Predict scales
    scale_features = self._scale_fc(x)
    scales = self._scale_output(scale_features)

    outputs = {}

    if is_batched_rois:
      positions = tf.reshape(positions, [batch_size, num_rois, 2])
      scales = tf.reshape(scales, [batch_size, num_rois, 1])

    outputs['positions'] = positions
    outputs['scales'] = scales

    if self._use_depth_estimation:
      depth_features = self._depth_fc(x)
      depths = self._depth_output(depth_features)
      if is_batched_rois:
        depths = tf.reshape(depths, [batch_size, num_rois, 1])
      outputs['depths'] = depths

      # Calculate 3D distance matrix
      distance_matrix = self._compute_3d_distance_matrix(
          positions, depths, scales)
    else:
      # Calculate 2D distance matrix
      distance_matrix = self._compute_2d_distance_matrix(positions, scales)

    outputs['distance_matrix'] = distance_matrix

    return outputs

  def _compute_2d_distance_matrix(
      self,
      positions: tf.Tensor,
      scales: tf.Tensor
  ) -> tf.Tensor:
    """Compute 2D pairwise distance matrix.

    Args:
      positions: Positions [batch, num_rois, 2].
      scales: Scales [batch, num_rois, 1].

    Returns:
      Distance matrix [batch, num_rois, num_rois].
    """
    # Expand dims for broadcasting
    pos_i = tf.expand_dims(positions, 2)  # [batch, num_rois, 1, 2]
    pos_j = tf.expand_dims(positions, 1)  # [batch, 1, num_rois, 2]

    # Compute Euclidean distances
    diff = pos_i - pos_j  # [batch, num_rois, num_rois, 2]
    distances = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1) + 1e-8)

    # Scale distances based on estimated person scales (for metric estimation)
    avg_scale = (tf.expand_dims(scales, 2) + tf.expand_dims(scales, 1)) / 2
    avg_scale = tf.squeeze(avg_scale, -1)

    # Convert to metric distance (assuming average person height ~1.7m)
    metric_distances = distances * self._max_distance / (avg_scale + 0.1)

    return tf.clip_by_value(metric_distances, 0, self._max_distance)

  def _compute_3d_distance_matrix(
      self,
      positions: tf.Tensor,
      depths: tf.Tensor,
      scales: tf.Tensor
  ) -> tf.Tensor:
    """Compute 3D pairwise distance matrix using depth information.

    Args:
      positions: Positions [batch, num_rois, 2].
      depths: Depths [batch, num_rois, 1].
      scales: Scales [batch, num_rois, 1].

    Returns:
      Distance matrix [batch, num_rois, num_rois].
    """
    # Combine position and depth for 3D coordinates
    positions_3d = tf.concat([positions, depths], axis=-1)  # [batch, num_rois, 3]

    # Expand dims for broadcasting
    pos_i = tf.expand_dims(positions_3d, 2)  # [batch, num_rois, 1, 3]
    pos_j = tf.expand_dims(positions_3d, 1)  # [batch, 1, num_rois, 3]

    # Compute 3D Euclidean distances
    diff = pos_i - pos_j  # [batch, num_rois, num_rois, 3]
    distances = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1) + 1e-8)

    # Scale to metric distance
    metric_distances = distances * self._max_distance

    return tf.clip_by_value(metric_distances, 0, self._max_distance)

  def get_config(self):
    config = super().get_config()
    config.update({
        'num_convs': self._num_convs,
        'num_filters': self._num_filters,
        'distance_method': self._distance_method,
        'max_distance': self._max_distance,
        'num_distance_bins': self._num_distance_bins,
        'use_depth_estimation': self._use_depth_estimation,
        'use_batch_norm': self._use_batch_norm,
        'activation': self._activation,
    })
    return config


@tf.keras.utils.register_keras_serializable(package='Vision')
class CrowdDensityHead(tf.keras.layers.Layer):
  """Crowd density estimation head.

  This head generates a density map for crowd counting and density analysis.
  """

  def __init__(
      self,
      num_convs: int = 4,
      num_filters: int = 256,
      output_stride: int = 4,
      use_batch_norm: bool = True,
      activation: str = 'relu',
      kernel_regularizer: Optional[tf.keras.regularizers.Regularizer] = None,
      **kwargs):
    """Initializes the CrowdDensityHead.

    Args:
      num_convs: Number of convolutional layers.
      num_filters: Number of filters in conv layers.
      output_stride: Stride of output relative to input.
      use_batch_norm: Whether to use batch normalization.
      activation: Activation function name.
      kernel_regularizer: Regularizer for kernel weights.
      **kwargs: Additional arguments for Layer.
    """
    super().__init__(**kwargs)
    self._num_convs = num_convs
    self._num_filters = num_filters
    self._output_stride = output_stride
    self._use_batch_norm = use_batch_norm
    self._activation = activation
    self._kernel_regularizer = kernel_regularizer

    self._convs = []
    self._norms = []

    for i in range(num_convs):
      self._convs.append(
          layers.Conv2D(
              num_filters,
              kernel_size=3,
              padding='same',
              kernel_regularizer=kernel_regularizer,
              name=f'density_conv_{i}'))
      if use_batch_norm:
        self._norms.append(
            layers.BatchNormalization(name=f'density_bn_{i}'))

    self._activation_layer = layers.Activation(activation)

    # Upsampling layers to increase resolution
    self._upsample_convs = []
    self._upsample_norms = []
    num_upsample = max(0, int(tf.math.log(float(output_stride)) / tf.math.log(2.0)))

    for i in range(num_upsample):
      self._upsample_convs.append(
          layers.Conv2DTranspose(
              num_filters // (2 ** (i + 1)),
              kernel_size=4,
              strides=2,
              padding='same',
              kernel_regularizer=kernel_regularizer,
              name=f'density_upsample_{i}'))
      if use_batch_norm:
        self._upsample_norms.append(
            layers.BatchNormalization(name=f'density_upsample_bn_{i}'))

    # Final density map output
    self._density_output = layers.Conv2D(
        1,
        kernel_size=1,
        activation='relu',  # Density should be non-negative
        kernel_regularizer=kernel_regularizer,
        name='density_output')

  def call(
      self,
      features: dict,
      training: bool = False
  ) -> tf.Tensor:
    """Forward pass of the crowd density head.

    Args:
      features: Multi-scale feature dictionary from FPN.
      training: Whether in training mode.

    Returns:
      Density map with shape [batch, H, W, 1].
    """
    # Use the highest resolution feature map
    if isinstance(features, dict):
      # Get the feature map with highest resolution (lowest level)
      min_level = min(int(k) for k in features.keys())
      x = features[str(min_level)]
    else:
      x = features

    for i in range(self._num_convs):
      x = self._convs[i](x)
      if self._use_batch_norm:
        x = self._norms[i](x, training=training)
      x = self._activation_layer(x)

    # Upsample to increase resolution
    for i in range(len(self._upsample_convs)):
      x = self._upsample_convs[i](x)
      if self._use_batch_norm and i < len(self._upsample_norms):
        x = self._upsample_norms[i](x, training=training)
      x = self._activation_layer(x)

    density_map = self._density_output(x)

    return density_map

  def get_config(self):
    config = super().get_config()
    config.update({
        'num_convs': self._num_convs,
        'num_filters': self._num_filters,
        'output_stride': self._output_stride,
        'use_batch_norm': self._use_batch_norm,
        'activation': self._activation,
    })
    return config
