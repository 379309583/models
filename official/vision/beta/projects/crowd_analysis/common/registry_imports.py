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

"""Registry imports for crowd analysis.

This module imports all necessary components to register them with
the TensorFlow Model Garden registry system.
"""

# pylint: disable=unused-import
# Import configs to register experiment factories
from official.vision.beta.projects.crowd_analysis.configs import crowd_analysis

# Import tasks to register task classes
from official.vision.beta.projects.crowd_analysis.tasks import crowd_analysis_task

# Import common model garden components
from official.common import registry_imports as common_registry_imports
# pylint: enable=unused-import
