add_library(transpose_kernels STATIC
    kernel_registry.cu
    transpose_naive.cu
    transpose_v2_tiled.cu
)

target_include_directories(transpose_kernels
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(transpose_kernels PUBLIC CUDA::cudart)
