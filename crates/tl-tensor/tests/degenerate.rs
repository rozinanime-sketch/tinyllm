//! Вырожденные формы: пустые размерности не должны паниковать и не должны давать NaN,
//! где результат определён.

use tl_tensor::Tensor;

#[test]
fn empty_batch_and_empty_axis_do_not_panic() {
    // [0, 3] — пустой батч: срез и сумма по последней оси дают пустые результаты
    let empty_rows = Tensor::zeros(&[0, 3]);
    assert_eq!(empty_rows.slice_rows(0, 0).shape(), &[0, 3]);
    assert_eq!(empty_rows.sum_last().shape(), &[0, 1]);

    // [2, 0] — пустое последнее измерение: сумма по нему равна нулю
    let empty_axis = Tensor::zeros(&[2, 0]);
    assert_eq!(empty_axis.sum_last().shape(), &[2, 1]);
    assert_eq!(empty_axis.sum_last().to_vec(), vec![0.0, 0.0]);
}

#[test]
fn rms_norm_and_mean_on_empty_shapes() {
    // gamma имеет длину 0: нормировать нечего, форма сохраняется
    let x = Tensor::zeros(&[2, 0]);
    let gamma = Tensor::zeros(&[0]);
    assert_eq!(x.rms_norm(&gamma, 1e-5).shape(), &[2, 0]);

    // Среднее по пустому тензору определено как NaN, а не паника
    assert!(Tensor::zeros(&[0]).mean().item().is_nan());
}

#[test]
fn matmul_with_empty_inner_dimension_is_zero() {
    // [2, 0] × [0, 3]: пустое внутреннее измерение — нулевая матрица, а не деление на ноль
    let product = Tensor::zeros(&[2, 0]).matmul(&Tensor::zeros(&[0, 3]));
    assert_eq!(product.shape(), &[2, 3]);
    assert!(product.to_vec().iter().all(|&x| x == 0.0));
}

#[test]
fn scatter_backward_with_empty_batch() {
    // Пустой батч: обратный проход не должен делить на b·t
    let a = Tensor::zeros(&[0, 4, 3]).into_param();
    let out = a.scatter_cols(&[], 3);
    assert_eq!(out.shape(), &[0, 4, 3]);
    out.sum().backward(); // здесь раньше падало деление на b·t
}
