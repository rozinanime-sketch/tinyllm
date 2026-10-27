// Общее для поэлементных ядер: каждый поток обходит элементы с шагом во всю сетку,
// так одного запуска хватает на любой размер (групп в запуске не больше 65535).
layout(local_size_x = 256) in;
#define FOR_EACH(n) for (uint i = gl_GlobalInvocationID.x; i < (n); i += gl_NumWorkGroups.x * 256u)

float sigm(float v) { return 1.0 / (1.0 + exp(-v)); }
// tanh через exp: встроенный на больших |v| у некоторых драйверов даёт NaN
float tanh_safe(float v) { return 1.0 - 2.0 / (exp(2.0 * v) + 1.0); }

// x^p как powf в Rust: для отрицательного x и целого p знак по чётности
float pow_rs(float x, float p) {
    if (x >= 0.0) return pow(x, p);
    if (p != floor(p)) return 0.0 / 0.0;
    float r = pow(-x, p);
    return mod(p, 2.0) == 1.0 ? -r : r;
}

const float GELU_C = 0.7978846, GELU_A = 0.044715;
float gelu(float x) { return 0.5 * x * (1.0 + tanh_safe(GELU_C * (x + GELU_A * x * x * x))); }
float gelu_grad(float x) {
    float t = tanh_safe(GELU_C * (x + GELU_A * x * x * x));
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * GELU_A * x * x);
}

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
