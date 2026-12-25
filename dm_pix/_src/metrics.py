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
"""Functions to compare image pairs.

All functions expect float-encoded images, with values in [0, 1], with NHWC
shapes. Each image metric function returns a scalar for each image pair.
"""

from typing import Callable, Optional

import chex
import jax
import jax.numpy as jnp

# DO NOT REMOVE - Logging lib.


def mae(
    a: chex.Array,
    b: chex.Array,
    *,
    ignore_nans: bool = False,
) -> chex.Numeric:
  """Returns the Mean Absolute Error between `a` and `b`.

  Args:
    a: First image (or set of images).
    b: Second image (or set of images).
    ignore_nans: If True, will ignore NaNs in the inputs.

  Returns:
    MAE between `a` and `b`.
  """
  # DO NOT REMOVE - Logging usage.

  chex.assert_rank([a, b], {3, 4})
  chex.assert_type([a, b], float)
  chex.assert_equal_shape([a, b])
  mean_fn = jnp.nanmean if ignore_nans else jnp.mean
  return mean_fn(jnp.abs(a - b), axis=(-3, -2, -1))  # pyrefly: ignore[unsupported-operation]


def mse(
    a: chex.Array,
    b: chex.Array,
    *,
    ignore_nans: bool = False,
) -> chex.Numeric:
  """Returns the Mean Squared Error between `a` and `b`.

  Args:
    a: First image (or set of images).
    b: Second image (or set of images).
    ignore_nans: If True, will ignore NaNs in the inputs.

  Returns:
    MSE between `a` and `b`.
  """
  # DO NOT REMOVE - Logging usage.

  chex.assert_rank([a, b], {3, 4})
  chex.assert_type([a, b], float)
  chex.assert_equal_shape([a, b])
  mean_fn = jnp.nanmean if ignore_nans else jnp.mean
  # Square in at least float32 so a finite mean can survive large residuals.
  dtype = jnp.result_type(a, b)
  compute_dtype = jnp.float32 if jnp.finfo(dtype).bits < 32 else dtype
  residual = (
      jnp.asarray(a, dtype=compute_dtype)
      - jnp.asarray(b, dtype=compute_dtype)
  )
  return mean_fn(jnp.square(residual), axis=(-3, -2, -1)).astype(dtype)


def psnr(
    a: chex.Array,
    b: chex.Array,
    *,
    ignore_nans: bool = False,
) -> chex.Numeric:
  """Returns the Peak Signal-to-Noise Ratio between `a` and `b`.

  Assumes that the dynamic range of the images (the difference between the
  maximum and the minimum allowed values) is 1.0.

  Args:
    a: First image (or set of images).
    b: Second image (or set of images).
    ignore_nans: If True, will ignore NaNs in the inputs.

  Returns:
    PSNR in decibels between `a` and `b`.
  """
  # DO NOT REMOVE - Logging usage.

  chex.assert_rank([a, b], {3, 4})
  chex.assert_type([a, b], float)
  chex.assert_equal_shape([a, b])
  return -10.0 * jnp.log(mse(a, b, ignore_nans=ignore_nans)) / jnp.log(10.0)


def rmse(
    a: chex.Array,
    b: chex.Array,
    *,
    ignore_nans: bool = False,
) -> chex.Array:
  """Returns the Root Mean Squared Error between `a` and `b`.

  Args:
    a: First image (or set of images).
    b: Second image (or set of images).
    ignore_nans: If True, will ignore NaNs in the inputs.

  Returns:
    RMSE between `a` and `b`.
  """
  # DO NOT REMOVE - Logging usage.

  chex.assert_rank([a, b], {3, 4})
  chex.assert_type([a, b], float)
  chex.assert_equal_shape([a, b])
  return jnp.sqrt(mse(a, b, ignore_nans=ignore_nans))


def simse(
    a: chex.Array,
    b: chex.Array,
    *,
    ignore_nans: bool = False,
) -> chex.Numeric:
  """Returns the Scale-Invariant Mean Squared Error between `a` and `b`.

  For each image pair, a scaling factor for `b` is computed as the solution to
  the following problem:

    min_alpha || vec(a) - alpha * vec(b) ||_2^2

  where `a` and `b` are flattened, i.e., vec(x) = np.flatten(x). The MSE between
  the optimally scaled `b` and `a` is returned: mse(a, alpha*b).

  This is a scale-invariant metric, so for example: simse(x, y) == sims(x, y*5).
  If b contains only zeros, the optimal prediction is zero and the result is
  the mean squared value of a.

  This metric was used in "Shape, Illumination, and Reflectance from Shading" by
  Barron and Malik, TPAMI, '15.

  Args:
    a: First image (or set of images).
    b: Second image (or set of images).
    ignore_nans: If True, will ignore NaNs in the inputs.

  Returns:
    SIMSE between `a` and `b`.
  """
  # DO NOT REMOVE - Logging usage.

  chex.assert_rank([a, b], {3, 4})
  chex.assert_type([a, b], float)
  chex.assert_equal_shape([a, b])

  # Both the products and their sums can overflow before fitting the scale.
  dtype = jnp.result_type(a, b)
  compute_dtype = jnp.float32 if jnp.finfo(dtype).bits < 32 else dtype
  a = jnp.asarray(a, dtype=compute_dtype)
  b = jnp.asarray(b, dtype=compute_dtype)
  sum_fn = jnp.nansum if ignore_nans else jnp.sum
  a_dot_b = sum_fn((a * b), axis=(-3, -2, -1), keepdims=True)
  b_squared = b * b
  if ignore_nans:
    # Fit the scale on the same paired pixels used in the numerator and MSE.
    b_squared = jnp.where(jnp.isnan(a), jnp.nan, b_squared)
  b_dot_b = sum_fn(b_squared, axis=(-3, -2, -1), keepdims=True)
  # Scaling a zero comparison image always predicts zero. The inner jnp.where
  # keeps the division safe even during backpropagation. The outer jnp.where
  # selects a scale of zero when the comparison norm is zero.
  nonzero_norm = b_dot_b > 0
  alpha = jnp.where(
      nonzero_norm,
      a_dot_b / jnp.where(nonzero_norm, b_dot_b, 1.0),
      0.0,
  )
  return jnp.asarray(mse(a, alpha * b, ignore_nans=ignore_nans), dtype=dtype)


def ssim(
    a: chex.Array,
    b: chex.Array,
    *,
    max_val: float = 1.0,
    filter_size: int = 11,
    filter_sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    return_map: bool = False,
    precision=jax.lax.Precision.HIGHEST,
    filter_fn: Optional[Callable[[chex.Array], chex.Array]] = None,
    ignore_nans: bool = False,
) -> chex.Numeric:
  """Computes the structural similarity index (SSIM) between image pairs.

  This function is based on the standard SSIM implementation from:
  Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli,
  "Image quality assessment: from error visibility to structural similarity",
  in IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600-612, 2004.

  This function was modeled after tf.image.ssim, and should produce comparable
  output.

  Note: the true SSIM is only defined on grayscale. This function does not
  perform any colorspace transform. If the input is in a color space, then it
  will compute the average SSIM.

  Args:
    a: First image (or set of images).
    b: Second image (or set of images).
    max_val: The maximum magnitude that `a` or `b` can have.
    filter_size: Window size (>= 1). Image height and width must be at least
      this large. Ignored if `filter_fn` is given.
    filter_sigma: The bandwidth of the Gaussian used for filtering (> 0.).
    k1: One of the SSIM dampening parameters (> 0.).
    k2: One of the SSIM dampening parameters (> 0.).
    return_map: If True, will cause the per-pixel SSIM "map" to be returned.
    precision: The numerical precision to use when performing convolution.
    filter_fn: An optional argument for overriding the filter function used by
      SSIM, which would otherwise be a 2D Gaussian blur specified by filter_size
      and filter_sigma.
    ignore_nans: If True, will ignore NaNs in the inputs.

  Returns:
    Each image's mean SSIM, or a tensor of individual values if `return_map`.

  Raises:
    ValueError: If `filter_fn` is None and the image height or width is smaller
      than `filter_size`.
  """
  # DO NOT REMOVE - Logging usage.

  chex.assert_rank([a, b], {3, 4})
  chex.assert_type([a, b], float)
  chex.assert_equal_shape([a, b])

  if filter_fn is None:
    # `jnp.convolve` swaps its arguments if the filter is longer than the image,
    # which would silently return a wrong score.
    height, width = a.shape[-3:-1]
    if min(height, width) < int(filter_size):
      raise ValueError(
          f"Image height and width must be at least filter_size {filter_size}, "
          f"got {height}x{width}."
      )

    # Construct a 1D Gaussian blur filter.
    hw = filter_size // 2
    shift = (2 * hw - filter_size + 1) / 2
    f_i = ((jnp.arange(filter_size) - hw + shift) / filter_sigma) ** 2
    filt = jnp.exp(-0.5 * f_i)
    filt /= jnp.sum(filt)

    # Construct a 1D convolution.
    def filter_fn_1(z):
      return jnp.convolve(z, filt, mode="valid", precision=precision)

    filter_fn_vmap = jax.vmap(filter_fn_1)

    # Apply the vectorized filter along the y axis.
    def filter_fn_y(z):
      z_flat = jnp.moveaxis(z, -3, -1).reshape((-1, z.shape[-3]))
      z_filtered_shape = ((z.shape[-4],) if z.ndim == 4 else ()) + (
          z.shape[-2],
          z.shape[-1],
          -1,
      )
      z_filtered = jnp.moveaxis(
          filter_fn_vmap(z_flat).reshape(z_filtered_shape), -1, -3
      )
      return z_filtered

    # Apply the vectorized filter along the x axis.
    def filter_fn_x(z):
      z_flat = jnp.moveaxis(z, -2, -1).reshape((-1, z.shape[-2]))
      z_filtered_shape = ((z.shape[-4],) if z.ndim == 4 else ()) + (
          z.shape[-3],
          z.shape[-1],
          -1,
      )
      z_filtered = jnp.moveaxis(
          filter_fn_vmap(z_flat).reshape(z_filtered_shape), -1, -2
      )
      return z_filtered

    # Apply the blur in both x and y.
    filter_fn = lambda z: filter_fn_y(filter_fn_x(z))

  mu0 = filter_fn(a)
  mu1 = filter_fn(b)
  mu00 = mu0 * mu0
  mu11 = mu1 * mu1
  mu01 = mu0 * mu1
  sigma00 = filter_fn(a**2) - mu00  # pyrefly: ignore[unsupported-operation]
  sigma11 = filter_fn(b**2) - mu11  # pyrefly: ignore[unsupported-operation]
  sigma01 = filter_fn(a * b) - mu01  # pyrefly: ignore[unsupported-operation]

  # Clip the variances and covariances to valid values.
  # Variance must be non-negative:
  epsilon = jnp.finfo(jnp.float32).eps ** 2
  sigma00 = jnp.maximum(epsilon, sigma00)
  sigma11 = jnp.maximum(epsilon, sigma11)
  covariance_bound = jnp.sqrt(sigma00 * sigma11)
  sigma01 = jnp.clip(sigma01, -covariance_bound, covariance_bound)

  c1 = (k1 * max_val) ** 2
  c2 = (k2 * max_val) ** 2
  numer = (2 * mu01 + c1) * (2 * sigma01 + c2)
  denom = (mu00 + mu11 + c1) * (sigma00 + sigma11 + c2)
  ssim_map = numer / denom
  mean_fn = jnp.nanmean if ignore_nans else jnp.mean
  ssim_value = mean_fn(ssim_map, axis=tuple(range(-3, 0)))
  return ssim_map if return_map else ssim_value
