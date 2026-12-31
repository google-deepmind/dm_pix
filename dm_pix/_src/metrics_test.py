# Copyright 2021 DeepMind Technologies Limited. All Rights Reserved.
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
import functools
import os

from absl.testing import absltest
from absl.testing import parameterized
import chex
from dm_pix._src import metrics
import jax
import jax.numpy as jnp
import numpy as np
import tensorflow as tf


class MSETest(chex.TestCase, absltest.TestCase):

  def setUp(self):
    super().setUp()
    key = jax.random.PRNGKey(0)
    key1, key2 = jax.random.split(key)
    self._img1 = jax.random.uniform(
        key1,
        shape=(4, 32, 32, 3),
        minval=0.0,
        maxval=1.0,
    )
    self._img2 = jax.random.uniform(
        key2,
        shape=(4, 32, 32, 3),
        minval=0.0,
        maxval=1.0,
    )

  @chex.all_variants
  def test_mae_with_large_residual(self):
    mae = self.variant(metrics.mae)
    # The first difference overflows float16, but the image mean fits.
    a = jnp.array([[[[40000., 0.]]], [[[0., 6.]]]], dtype=jnp.float16)
    b = jnp.array([[[[-40000., 0.]]], [[[2., 2.]]]], dtype=jnp.float16)
    actual = mae(a, b)
    self.assertEqual(actual.dtype, a.dtype)
    np.testing.assert_array_equal(actual, jnp.array([40000., 3.], dtype=a.dtype))

  @chex.all_variants
  def test_mae_with_large_residual_ignore_nans(self):
    mae = self.variant(functools.partial(metrics.mae, ignore_nans=True))
    a = jnp.array([[[40000., 0., jnp.nan]]], dtype=jnp.float16)
    actual = mae(a, -a)
    self.assertEqual(actual.dtype, a.dtype)
    np.testing.assert_array_equal(actual, jnp.array(40000., dtype=a.dtype))

  @chex.all_variants
  def test_mse_with_large_residual(self):
    mse = self.variant(metrics.mse)
    # A single squared residual overflows float16, but its mean fits.
    for dtype in (jnp.float16, jnp.bfloat16):
      with self.subTest(dtype=dtype), jax.numpy_dtype_promotion("strict"):
        image = jnp.array([[[300., 0., 0., 0.]]], dtype=dtype)
        actual = mse(image, jnp.zeros_like(image))
        self.assertEqual(actual.dtype, image.dtype)
        np.testing.assert_array_equal(actual, jnp.array(22500., dtype=dtype))

  @chex.all_variants
  def test_float16_mse_ignore_nans(self):
    mse = self.variant(functools.partial(metrics.mse, ignore_nans=True))
    image = jnp.array([[[300., 0., 0., 0., jnp.nan]]], dtype=jnp.float16)
    actual = mse(image, jnp.zeros_like(image))
    np.testing.assert_array_equal(actual, jnp.array(22500., dtype=jnp.float16))

  @chex.all_variants
  def test_float16_mse_gradient(self):
    grad = self.variant(jax.grad(metrics.mse))
    image = jnp.array([[[300., 0., 0., 0.]]], dtype=jnp.float16)
    actual = grad(image, jnp.zeros_like(image))
    np.testing.assert_array_equal(actual, image / 2)

  @chex.all_variants
  def test_simse_low_precision_large_dot_product(self):
    simse = self.variant(metrics.simse)
    # Each product fits in float16, but the sum of 65536 ones does not.
    for dtype in (jnp.float16, jnp.bfloat16):
      with self.subTest(dtype=dtype), jax.numpy_dtype_promotion("strict"):
        image = jnp.ones((256, 256, 1), dtype=dtype)
        actual = simse(image, image)
        self.assertEqual(actual.dtype, image.dtype)
        np.testing.assert_array_equal(actual, jnp.array(0., dtype=image.dtype))

  @chex.all_variants
  def test_simse_float16_large_products_ignore_nans(self):
    simse = self.variant(functools.partial(metrics.simse, ignore_nans=True))
    a = jnp.array([[[300., 400., jnp.nan]]], dtype=jnp.float16)
    b = jnp.array([[[300., 300., 8.]]], dtype=jnp.float16)
    # The two valid predictions scale to 350.
    actual = simse(a, b)
    self.assertEqual(actual.dtype, a.dtype)
    np.testing.assert_array_equal(actual, jnp.array(2500., dtype=a.dtype))

  @chex.all_variants
  def test_psnr_match(self):
    psnr = self.variant(metrics.psnr)
    values_jax = psnr(self._img1, self._img2)

    values_tf = tf.image.psnr(self._img1, self._img2, max_val=1.0).numpy()

    np.testing.assert_allclose(values_jax, values_tf, rtol=1e-3, atol=1e-3)

  @chex.all_variants
  def test_psnr_ignore_nans(self):
    psnr = self.variant(functools.partial(metrics.psnr, ignore_nans=True))

    values_jax_nan = psnr(
        self._img1.at[:, 0, 0, 0].set(np.nan),
        self._img1.at[:, 0, 0, 0].set(np.nan),
    )

    assert not np.any(np.isnan(values_jax_nan))

  @chex.all_variants
  def test_simse_invariance(self):
    simse = self.variant(metrics.simse)

    simse_jax = simse(self._img1, self._img1 * 2.0)

    np.testing.assert_allclose(simse_jax, np.zeros(4), rtol=1e-6, atol=1e-6)

  @chex.all_variants
  def test_simse_ignore_nans(self):
    simse = self.variant(functools.partial(metrics.simse, ignore_nans=True))

    simse_jax_nan = simse(
        self._img1.at[:, 0, 0, 0].set(np.nan),
        self._img1.at[:, 0, 0, 0].set(np.nan),
    )

    assert not np.any(np.isnan(simse_jax_nan))


class SIMSEMissingPixelsTest(chex.TestCase, parameterized.TestCase):

  @chex.all_variants
  @parameterized.product(
      mask=("first", "second", "different", "matching", "none"),
      batched=(False, True),
  )
  def test_matches_paired_least_squares(self, mask, batched):
    a, b, expected = _simse_missing_pixels_inputs(mask, batched)
    simse = self.variant(functools.partial(metrics.simse, ignore_nans=True))
    actual = simse(jnp.asarray(a), jnp.asarray(b))
    self.assertTrue(hasattr(actual, "shape"))
    self.assertEqual(actual.shape, expected.shape)
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-5)
    np.testing.assert_allclose(
        simse(a, b * 0.4), expected, atol=1e-7, rtol=1e-5
    )

  @chex.all_variants
  def test_unpaired_values_do_not_affect_fit(self):
    a = jnp.array([np.nan, 0.5]).reshape(1, 2, 1)
    simse = self.variant(functools.partial(metrics.simse, ignore_nans=True))
    for ignored_value in (0.0, 0.5, 1.0):
      b = jnp.array([ignored_value, 0.5]).reshape(1, 2, 1)
      np.testing.assert_allclose(simse(a, b), 0.0, atol=1e-8)

  @chex.all_variants
  def test_no_paired_pixels_remains_undefined(self):
    a = jnp.array([np.nan, 0.5]).reshape(1, 2, 1)
    b = jnp.array([0.5, np.nan]).reshape(1, 2, 1)
    simse = self.variant(functools.partial(metrics.simse, ignore_nans=True))
    self.assertTrue(jnp.isnan(simse(a, b)))

  @chex.all_variants
  def test_nan_propagation_without_ignore_is_unchanged(self):
    a = jnp.array([np.nan, 0.5]).reshape(1, 2, 1)
    b = jnp.ones_like(a)
    simse = self.variant(metrics.simse)
    self.assertTrue(jnp.isnan(simse(a, b)))

  @chex.all_variants
  def test_finite_input_gradients_are_unchanged(self):
    a = jnp.linspace(0.1, 0.9, 12).reshape((2, 3, 2))
    b = jnp.linspace(0.8, 0.2, 12).reshape((2, 3, 2))
    simse = self.variant(metrics.simse)
    simse_ignore_nans = self.variant(
        functools.partial(metrics.simse, ignore_nans=True)
    )
    expected = jax.grad(simse, argnums=(0, 1))(a, b)
    actual = jax.jit(jax.grad(simse_ignore_nans, argnums=(0, 1)))(a, b)
    for actual_gradient, expected_gradient in zip(actual, expected):
      np.testing.assert_allclose(
          actual_gradient, expected_gradient, atol=1e-7, rtol=1e-5
      )


class ZeroReferenceSimseTest(chex.TestCase, parameterized.TestCase):

  @chex.all_variants
  def test_zero_comparison_returns_mean_square(self):
    a = jnp.array([1.0, -2.0, 3.0, 4.0], dtype=jnp.float32).reshape(2, 2, 1)
    b = jnp.zeros_like(a)
    simse = self.variant(metrics.simse)
    np.testing.assert_allclose(simse(a, b), jnp.mean(a**2), rtol=1e-6)

  @chex.all_variants
  def test_mixed_batch_is_handled_per_image(self):
    a = jnp.array([[[[1.0]]], [[[2.0]]], [[[3.0]]]])
    b = jnp.array([[[[0.0]]], [[[1.0]]], [[[0.0]]]])
    simse = self.variant(metrics.simse)
    np.testing.assert_allclose(
        simse(a, b), jnp.array([1.0, 0.0, 9.0]), atol=1e-6
    )

  @chex.all_variants
  def test_nan_ignoring_preserves_valid_zero_reference_pixels(self):
    a = jnp.array([1.0, 2.0, jnp.nan]).reshape(1, 3, 1)
    b = jnp.array([0.0, 0.0, jnp.nan]).reshape(1, 3, 1)
    simse = self.variant(functools.partial(metrics.simse, ignore_nans=True))
    np.testing.assert_allclose(simse(a, b), 2.5, rtol=1e-6)

  @chex.all_variants
  def test_nonzero_comparison_remains_scale_invariant(self):
    a = jnp.array([1.0, 2.0, 3.0, 4.0]).reshape(2, 2, 1)
    b = 3.0 * a
    simse = self.variant(metrics.simse)
    np.testing.assert_allclose(simse(a, b), 0.0, atol=1e-6)
    b_grad = jax.grad(simse, argnums=1)(a, b)
    self.assertTrue(jnp.all(jnp.isfinite(b_grad)))

  @chex.all_variants
  def test_zero_reference_value_and_gradient_are_finite(self):
    a = jnp.array([1.0, 2.0, 3.0, 4.0]).reshape(2, 2, 1)
    b = jnp.zeros_like(a)
    simse = self.variant(metrics.simse)
    value_and_grad = jax.value_and_grad(simse, argnums=(0, 1))
    value, (a_grad, b_grad) = value_and_grad(a, b)
    np.testing.assert_allclose(value, jnp.mean(a**2))
    np.testing.assert_allclose(a_grad, 2 * a / a.size)
    np.testing.assert_array_equal(b_grad, jnp.zeros_like(b))

    value, (a_grad, b_grad) = value_and_grad(b, b)
    self.assertEqual(value, 0.0)
    np.testing.assert_array_equal(a_grad, jnp.zeros_like(b))
    np.testing.assert_array_equal(b_grad, jnp.zeros_like(b))


class SSIMTests(chex.TestCase, absltest.TestCase):

  @chex.all_variants
  def test_empty_batch(self):
    images = jnp.zeros((0, 12, 15, 3))
    score = self.variant(metrics.ssim)
    score_map = self.variant(functools.partial(metrics.ssim, return_map=True))
    self.assertEqual(score(images, images).shape, (0,))
    self.assertEqual(score_map(images, images).shape, (0, 2, 5, 3))

  @chex.all_variants
  def test_ssim_golden(self):
    """Test that the SSIM implementation matches the Tensorflow version."""

    key = jax.random.PRNGKey(0)
    for shape in ((2, 12, 12, 3), (12, 12, 3), (2, 12, 15, 3), (17, 12, 3)):
      for _ in range(4):
        (
            max_val_key,
            img0_key,
            img1_key,
            filter_size_key,
            filter_sigma_key,
            k1_key,
            k2_key,
            key,
        ) = jax.random.split(key, 8)
        max_val = jax.random.uniform(max_val_key, minval=0.1, maxval=3.0)
        img0 = max_val * jax.random.uniform(img0_key, shape=shape)
        img1 = max_val * jax.random.uniform(img1_key, shape=shape)
        filter_size = jax.random.randint(
            filter_size_key, shape=(), minval=1, maxval=10
        )
        filter_sigma = jax.random.uniform(
            filter_sigma_key, shape=(), minval=0.1, maxval=10.0
        )
        k1 = jax.random.uniform(k1_key, shape=(), minval=0.001, maxval=0.1)
        k2 = jax.random.uniform(k2_key, shape=(), minval=0.001, maxval=0.1)

        ssim_gt = tf.image.ssim(
            img0,
            img1,
            max_val,
            filter_size=filter_size,
            filter_sigma=filter_sigma,
            k1=k1,
            k2=k2,
        ).numpy()
        for return_map in [False, True]:
          ssim_fn = self.variant(
              functools.partial(
                  metrics.ssim,
                  max_val=max_val,  # pyrefly: ignore[bad-argument-type]
                  filter_size=filter_size,  # pyrefly: ignore[bad-argument-type]
                  filter_sigma=filter_sigma,  # pyrefly: ignore[bad-argument-type]
                  k1=k1,  # pyrefly: ignore[bad-argument-type]
                  k2=k2,  # pyrefly: ignore[bad-argument-type]
                  return_map=return_map,
              )
          )

          ssim = ssim_fn(img0, img1)

          if not return_map:
            np.testing.assert_allclose(ssim, ssim_gt, atol=1e-5, rtol=1e-5)
          else:
            np.testing.assert_allclose(
                np.mean(ssim, list(range(-3, 0))), ssim_gt, atol=1e-5, rtol=1e-5  # pyrefly: ignore[no-matching-overload]
            )
          self.assertLessEqual(np.max(ssim), 1.0)
          self.assertGreaterEqual(np.min(ssim), -1.0)

  @chex.all_variants
  def test_ssim_lowerbound(self):
    """Test the unusual corner case where SSIM is -1."""
    filter_size = 11
    grid_coords = [np.linspace(-1, 1, filter_size)] * 2
    img = np.meshgrid(*grid_coords)[0][np.newaxis, ..., np.newaxis]
    eps = 1e-5
    ssim_fn = self.variant(
        functools.partial(
            metrics.ssim,
            max_val=1.0,
            filter_size=filter_size,
            filter_sigma=1.5,
            k1=eps,
            k2=eps,
        )
    )

    ssim = ssim_fn(img, -img)

    np.testing.assert_allclose(ssim, -np.ones_like(ssim), atol=1e-5, rtol=1e-5)

  @chex.all_variants
  def test_ssim_finite_grad(self):
    """Test that SSIM produces a finite gradient on large flat regions."""
    img = np.zeros((64, 64, 3))

    grad = self.variant(jax.grad(metrics.ssim))(img, img)

    np.testing.assert_equal(grad, np.zeros_like(grad))

  @chex.all_variants
  def test_ssim_ignore_nans(self):
    """Test that SSIM ignores NaNs."""
    ssim_fn = self.variant(
        functools.partial(
            metrics.ssim,
            max_val=1.0,
            filter_size=11,
            filter_sigma=1.5,
            k1=0.01,
            k2=0.03,
            ignore_nans=True,
        )
    )
    key = jax.random.PRNGKey(0)
    _, key1 = jax.random.split(key)
    img = jax.random.uniform(
        key1,
        shape=(4, 32, 32, 3),
        minval=0.0,
        maxval=1.0,
    )

    ssim = ssim_fn(
        img.at[:, 0, 0, 0].set(np.nan), img.at[:, 0, 0, 0].set(np.nan)
    )

    assert not np.any(np.isnan(ssim))

  @chex.all_variants
  @parameterized.product(
      batch=[False, True], channels=[1, 3], custom_filter=[False, True]
  )
  def test_zero_covariance_gradient_matches_independent_formula(
      self, batch, channels, custom_filter
  ):
    a, b = _ssim_gradient_images(batch, channels)
    kwargs = (
        {"filter_fn": _mean_filter}
        if custom_filter
        else {"filter_size": 2, "filter_sigma": 1.0}
    )
    ssim = self.variant(functools.partial(metrics.ssim, **kwargs))
    objective = lambda x: ssim(a, x).sum()
    reference = lambda x: _smooth_ssim(a, x).sum()
    expected = jax.value_and_grad(reference)(b)
    for fn in (
        jax.value_and_grad(objective),
        jax.jit(jax.value_and_grad(objective)),
    ):
      actual = fn(b)
      for value, target in zip(actual, expected):
        np.testing.assert_allclose(value, target, rtol=3e-6, atol=1e-7)
    _, tangent = jax.jvp(objective, (b,), (a - 0.5,))
    step = 0.01
    finite_diff = (
        objective(b + step * (a - 0.5)) - objective(b - step * (a - 0.5))
    ) / (2 * step)
    np.testing.assert_allclose(tangent, finite_diff, rtol=5e-4, atol=1e-6)

  @chex.all_variants
  def test_default_gaussian_passes_gradients_at_a_zero_second_image(self):
    a, b = _ssim_gradient_images()
    b = jnp.zeros_like(b)
    ssim = self.variant(functools.partial(metrics.ssim, filter_size=2))
    actual = jax.jit(jax.value_and_grad(lambda x: ssim(a, x)))(b)
    expected = jax.value_and_grad(lambda x: _smooth_ssim(a, x))(b)
    for value, target in zip(actual, expected):
      np.testing.assert_allclose(value, target, rtol=3e-6, atol=1e-8)

  @chex.all_variants
  @parameterized.parameters(-0.5, 0.5)
  def test_nonzero_covariance_values_and_gradients_are_preserved(self, weight):
    a, b = _ssim_gradient_images()
    b = b + weight * (a - 0.5)
    ssim = self.variant(functools.partial(metrics.ssim, filter_fn=_mean_filter))
    actual = jax.value_and_grad(lambda x: ssim(a, x))(b)
    expected = jax.value_and_grad(lambda x: _smooth_ssim(a, x))(b)
    for value, target in zip(actual, expected):
      np.testing.assert_allclose(value, target, rtol=3e-6, atol=1e-7)

  @chex.all_variants
  def test_correlation_parameter_can_learn_from_zero(self):
    a, b = _ssim_gradient_images()
    ssim = self.variant(
        functools.partial(metrics.ssim, filter_size=2, filter_sigma=1.0)
    )
    score = lambda parameter: ssim(a, b + parameter * (a - 0.5))
    parameter = jnp.array(0.0)
    derivative = jax.jit(jax.grad(score))(parameter)
    self.assertGreater(float(derivative), 0.9)
    self.assertGreater(
        float(score(parameter + 0.1 * derivative)), float(score(parameter))
    )

  @chex.all_variants
  @parameterized.parameters(False, True)
  def test_map_and_identity_scores_keep_existing_values(self, negative):
    a, _ = _ssim_gradient_images(batch=True)
    b = 1 - a if negative else a
    ssim = self.variant(
        functools.partial(metrics.ssim, filter_size=2, return_map=True)
    )
    actual = ssim(a, b)
    expected = _smooth_ssim(a, b)
    np.testing.assert_allclose(
        actual.mean(axis=(-3, -2, -1)), expected, rtol=3e-6, atol=1e-7
    )
    self.assertEqual(actual.shape, (2, 1, 1, 1))


def _mean_filter(x):
  return jnp.mean(x, axis=(-3, -2), keepdims=True)


def _smooth_ssim(a, b):
  ma, mb = _mean_filter(a), _mean_filter(b)
  va, vb = _mean_filter((a - ma) ** 2), _mean_filter((b - mb) ** 2)
  covariance = _mean_filter((a - ma) * (b - mb))
  # These fixtures have valid covariance, so no clipping is required.
  result = (
      (2 * ma * mb + 0.01**2)
      * (2 * covariance + 0.03**2)
      / ((ma**2 + mb**2 + 0.01**2) * (va + vb + 0.03**2))
  )
  return result.mean(axis=(-3, -2, -1))


def _ssim_gradient_images(batch=False, channels=1):
  a = jnp.array([[0.75, 0.75], [0.25, 0.25]])[..., None]
  b = jnp.array([[0.75, 0.25], [0.75, 0.25]])[..., None]
  a, b = jnp.repeat(a, channels, -1), jnp.repeat(b, channels, -1)
  if batch:
    a, b = jnp.stack([a, a]), jnp.stack([b, b])
  return a, b


def _simse_reference(a, b):
  valid = ~np.isnan(a) & ~np.isnan(b)
  a, b = a[valid], b[valid]
  scale = np.dot(a, b) / np.dot(b, b)
  return np.mean((a - scale * b) ** 2)


def _simse_missing_pixels_inputs(mask, batched):
  dtype = np.float64 if jax.config.x64_enabled else np.float32
  a = np.linspace(0.1, 0.9, 12, dtype=dtype).reshape((2, 3, 2))
  b = np.linspace(0.9, 0.2, 12, dtype=dtype).reshape((2, 3, 2))
  if mask in ("first", "different", "matching"):
    a[0, 0, 0] = np.nan
  if mask in ("second", "matching"):
    b[0, 0, 0] = np.nan
  elif mask == "different":
    b[1, 2, 1] = np.nan
  if batched:
    a = np.stack((a, np.flip(a), np.full_like(a, 0.3)))
    b = np.stack((b, np.flip(b) * 0.4, np.full_like(b, 0.6)))
    expected = np.array([_simse_reference(x, y) for x, y in zip(a, b)])
  else:
    expected = _simse_reference(a, b)
  return a, b, expected


if __name__ == "__main__":
  os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
  absltest.main()
