// Общее для ядер «по строкам»: одна рабочая группа из 256 потоков на строку,
// суммы и максимумы считаются деревом в общей памяти.
#define WG 256u
layout(local_size_x = 256) in;

shared float red[WG];

float group_sum(float v) {
    uint l = gl_LocalInvocationID.x;
    red[l] = v;
    barrier();
    for (uint s = WG / 2u; s > 0u; s >>= 1u) {
        if (l < s) red[l] += red[l + s];
        barrier();
    }
    float r = red[0];
    barrier();
    return r;
}

float group_max(float v) {
    uint l = gl_LocalInvocationID.x;
    red[l] = v;
    barrier();
    for (uint s = WG / 2u; s > 0u; s >>= 1u) {
        if (l < s) red[l] = max(red[l], red[l + s]);
        barrier();
    }
    float r = red[0];
    barrier();
    return r;
}

// Строки обходятся с шагом в число групп: строк может быть больше, чем групп в запуске.
#define FOR_ROWS(rows) for (uint row = gl_WorkGroupID.x; row < (rows); row += gl_NumWorkGroups.x)
#define FOR_COLS(d) for (uint j = gl_LocalInvocationID.x; j < (d); j += WG)
