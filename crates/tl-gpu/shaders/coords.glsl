// Координаты плоского индекса в форме из 4 измерений (лишние спереди — единицы).
uvec4 coords(uint i, uvec4 shape) {
    uvec4 c;
    c.w = i % shape.w; i /= shape.w;
    c.z = i % shape.z; i /= shape.z;
    c.y = i % shape.y; i /= shape.y;
    c.x = i;
    return c;
}
uvec4 contiguous_strides(uvec4 shape) {
    return uvec4(shape.y * shape.z * shape.w, shape.z * shape.w, shape.w, 1u);
}
