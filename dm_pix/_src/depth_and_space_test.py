# Copyright 2020 DeepMind Technologies Limited. All Rights Reserved.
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
import os

from absl.testing import parameterized
import chex
from dm_pix._src import depth_and_space
import numpy as np
import tensorflow as tf


class DepthAndSpaceTest(chex.TestCase, parameterized.TestCase):

  @chex.all_variants
  @parameterized.parameters(([1, 1, 1, 9], 3), ([2, 2, 2, 8], 2))
  def test_depth_to_space(self, input_shape, block_size):
    depth_to_space_fn = self.variant(
        depth_and_space.depth_to_space, static_argnums=1)
    inputs = np.arange(np.prod(input_shape), dtype=np.int32)
    inputs = np.reshape(inputs, input_shape)
    output_tf = tf.nn.depth_to_space(inputs, block_size).numpy()
    output_jax = depth_to_space_fn(inputs, block_size)
    np.testing.assert_array_equal(output_tf, output_jax)

  @chex.all_variants
  @parameterized.parameters(([1, 3, 3, 1], 3), ([2, 4, 4, 2], 2))
  def test_space_to_depth(self, input_shape, block_size):
    space_to_depth_fn = self.variant(
        depth_and_space.space_to_depth, static_argnums=1)
    inputs = np.arange(np.prod(input_shape), dtype=np.int32)
    inputs = np.reshape(inputs, input_shape)
    output_tf = tf.nn.space_to_depth(inputs, block_size).numpy()
    output_jax = space_to_depth_fn(inputs, block_size)
    np.testing.assert_array_equal(output_tf, output_jax)

  @chex.all_variants
  @parameterized.product(
      function_name=("depth_to_space", "space_to_depth"),
      block_size=(
          0,
          -1,
          -2,
          1.5,
          np.float64(2.0),
          True,
          False,
          np.bool_(True),
          np.bool_(False),
      ),
  )
  def test_invalid_block_size(self, function_name, block_size):
    transform = self.variant(
        getattr(depth_and_space, function_name), static_argnums=1
    )
    inputs = np.ones((4, 4, 4), dtype=np.float32)
    with self.assertRaisesRegex(
        ValueError, "block_size must be an integer >= 1"
    ):
      transform(inputs, block_size)

  @chex.all_variants
  @parameterized.parameters("depth_to_space", "space_to_depth")
  def test_invalid_block_size_batched(self, function_name):
    transform = self.variant(
        getattr(depth_and_space, function_name), static_argnums=1
    )
    inputs = np.ones((2, 4, 4, 4), dtype=np.float32)
    with self.assertRaisesRegex(ValueError, "block_size"):
      transform(inputs, 0)

  @chex.all_variants
  @parameterized.product(
      function_name=("depth_to_space", "space_to_depth"),
      shape=((3, 5, 2), (2, 3, 5, 2)),
  )
  def test_block_size_one_is_identity(self, function_name, shape):
    transform = self.variant(
        getattr(depth_and_space, function_name), static_argnums=1
    )
    inputs = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    np.testing.assert_array_equal(transform(inputs, 1), inputs)

  @chex.all_variants
  @parameterized.parameters(
      ((4, 4, 3), (2, 2, 12)),
      ((2, 4, 4, 3), (2, 2, 2, 12)),
      ((0, 4, 4, 3), (0, 2, 2, 12)),
  )
  def test_numpy_integer_round_trip(self, shape, packed_shape):
    pack = self.variant(depth_and_space.space_to_depth, static_argnums=1)
    unpack = self.variant(depth_and_space.depth_to_space, static_argnums=1)
    inputs = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    block_size = np.int64(2)
    packed = pack(inputs, block_size)
    self.assertEqual(packed.shape, packed_shape)
    np.testing.assert_array_equal(unpack(packed, block_size), inputs)


if __name__ == "__main__":
  os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
  tf.test.main()
