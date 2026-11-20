cmake_minimum_required(VERSION 3.20)

project(ai_c11_engine C)

option(TEPEGOZ_ENABLE_CUDA
       "Build the optional CUDA backend (disabled for CPU-only builds)"
       OFF)

set(TEPEGOZ_BACKEND_SOURCE engine/src/ml_backend_cuda_stub.c)
if (TEPEGOZ_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if (NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR
                "TEPEGOZ_ENABLE_CUDA=ON requires an NVIDIA CUDA Toolkit "
                "installation with nvcc available to CMake. The CPU-only "
                "build remains available with TEPEGOZ_ENABLE_CUDA=OFF.")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    if (NOT TARGET CUDA::cudart OR NOT TARGET CUDA::cublasLt)
        message(FATAL_ERROR
                "TEPEGOZ_ENABLE_CUDA=ON requires CUDA Runtime and cuBLASLt "
                "development targets from the CUDA Toolkit.")
    endif()
    if (WIN32)
        find_path(TEPEGOZ_CUDA_RUNTIME_DLL_DIR
                NAMES "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll"
                HINTS
                    "${CUDAToolkit_BIN_DIR}"
                    "${CUDAToolkit_BIN_DIR}/x64"
                NO_DEFAULT_PATH)
        find_path(TEPEGOZ_CUBLASLT_RUNTIME_DLL_DIR
                NAMES "cublasLt64_${CUDAToolkit_VERSION_MAJOR}.dll"
                HINTS
                    "${CUDAToolkit_BIN_DIR}"
                    "${CUDAToolkit_BIN_DIR}/x64"
                NO_DEFAULT_PATH)
        if (NOT TEPEGOZ_CUDA_RUNTIME_DLL_DIR OR
           NOT TEPEGOZ_CUBLASLT_RUNTIME_DLL_DIR)
            message(FATAL_ERROR
                    "TEPEGOZ_ENABLE_CUDA=ON could not locate the CUDA Runtime "
                    "and cuBLASLt DLL directories below the discovered "
                    "Toolkit bin path.")
        endif()
    endif()
    set(TEPEGOZ_BACKEND_SOURCE engine/src/ml_backend_cuda.cu)
endif()

execute_process(
        COMMAND git rev-parse HEAD
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE TEPEGOZ_GIT_COMMIT
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
if (NOT TEPEGOZ_GIT_COMMIT)
    set(TEPEGOZ_GIT_COMMIT "unknown")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(tepegoz_engine STATIC
        engine/src/ml_engine.c
        engine/src/ml_status.c
        engine/src/ml_log.c
        engine/src/ml_timer.c
        engine/src/ml_rng.c
        engine/src/ml_config.c
        engine/src/ml_banner.c
        engine/src/ml_build_info.c
        engine/src/ml_console.c
        engine/src/ml_string_utils.c
        engine/src/ml_validation.c
        engine/src/ml_cli.c
        engine/src/ml_tokenizer.c
        engine/src/ml_sha256.c
        engine/src/ml_dataset_manifest.c
        engine/src/ml_dataset_pipeline.c
        engine/src/top_dataset.c
        engine/src/top_tensor.c
        engine/src/top_vector.c
        engine/src/top_matrix.c
        engine/src/ml_model.c
        engine/src/ml_train.c
        engine/src/ml_train_checkpoint.c
        engine/src/ml_infer.c
        engine/src/ml_transformer.c
        engine/src/ml_transformer_train.c
        engine/src/ml_transformer_checkpoint.c
        engine/src/ml_transformer_infer.c
        engine/src/ml_scale_accounting.c
        engine/src/ml_backend.c
        ${TEPEGOZ_BACKEND_SOURCE}
)

target_include_directories(tepegoz_engine PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
)

if (TEPEGOZ_ENABLE_CUDA)
    set_target_properties(tepegoz_engine PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON)
    target_compile_definitions(tepegoz_engine PRIVATE TEPEGOZ_HAS_CUDA=1)
    target_link_libraries(tepegoz_engine PRIVATE CUDA::cudart CUDA::cublasLt)
endif()

# Required on Unix-like GCC/Clang builds because top_matrix/top_vector use math functions.
if (UNIX)
    target_link_libraries(tepegoz_engine PUBLIC m)
endif()

add_executable(engine_smoke
        engine/src/main.c
        engine/src/ml_smoke_test.c
        engine/src/ml_startup_tests.c
        engine/src/ml_milestone_gate.c
        engine/src/ml_timer_test.c
        engine/src/ml_rng_test.c
        engine/src/ml_cli_test.c
        engine/src/top_vector_test.c
        engine/src/top_dataset_test.c
        engine/src/top_tensor_test.c

        engine/src/top_matrix_test.c
        engine/src/ml_model_test.c
        engine/src/ml_train_test.c
        engine/src/ml_infer_test.c
        engine/src/ml_transformer_test.c
        engine/src/ml_transformer_runtime_test.c
)

target_link_libraries(engine_smoke PRIVATE tepegoz_engine)

enable_testing()
add_test(NAME engine_smoke COMMAND engine_smoke)
set_tests_properties(engine_smoke PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(engine_smoke PROPERTIES LABELS "aggregate;tr3")

add_executable(transformer_runtime_runner
        engine/tests/transformer_runtime_runner.c
        engine/src/ml_transformer_runtime_test.c
)
target_link_libraries(transformer_runtime_runner PRIVATE tepegoz_engine)
foreach(group training checkpoint-roundtrip checkpoint-corruption checkpoint-resume inference)
    string(REPLACE "-" "_" test_suffix "${group}")
    add_test(NAME "transformer_${test_suffix}"
             COMMAND transformer_runtime_runner "${group}")
    set_tests_properties("transformer_${test_suffix}" PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
            LABELS "transformer;tr3;${group}")
endforeach()
add_executable(dataset_close_failure engine/tests/dataset_close_failure.c)
target_link_libraries(dataset_close_failure PRIVATE tepegoz_engine)
add_test(NAME dataset_close_failure COMMAND dataset_close_failure)
add_executable(review_regressions engine/tests/review_regressions.c)
target_link_libraries(review_regressions PRIVATE tepegoz_engine)
add_test(NAME review_regressions COMMAND review_regressions)
add_executable(scale_accounting_tests engine/tests/scale_accounting_tests.c)
target_link_libraries(scale_accounting_tests PRIVATE tepegoz_engine)
add_test(NAME scale_accounting_tests COMMAND scale_accounting_tests)
set_tests_properties(scale_accounting_tests PROPERTIES LABELS "scale0;accounting")
add_executable(scale_profiler tools/scale_profile.c)
target_link_libraries(scale_profiler PRIVATE tepegoz_engine)
target_compile_definitions(scale_profiler PRIVATE
        TEPEGOZ_PROFILE_COMMIT="${TEPEGOZ_GIT_COMMIT}"
        TEPEGOZ_PROFILE_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
if (WIN32)
    target_link_libraries(scale_profiler PRIVATE psapi)
endif()
add_test(NAME scale_profiler_quick COMMAND scale_profiler --quick)
set_tests_properties(scale_profiler_quick PROPERTIES
        PASS_REGULAR_EXPRESSION "SCALE0 PROFILE RESULT: PASS"
        LABELS "scale0;profiling")
add_executable(scale_memory_report tools/scale_memory_report.c)
target_link_libraries(scale_memory_report PRIVATE tepegoz_engine)
add_test(NAME scale_memory_report COMMAND scale_memory_report)
set_tests_properties(scale_memory_report PROPERTIES
        PASS_REGULAR_EXPRESSION "SCALE0 MEMORY REPORT RESULT: PASS"
        LABELS "scale0;accounting")
add_executable(backend_tests engine/tests/backend_tests.c)
target_link_libraries(backend_tests PRIVATE tepegoz_engine)
if (TEPEGOZ_ENABLE_CUDA)
    target_compile_definitions(backend_tests PRIVATE TEPEGOZ_HAS_CUDA=1)
endif()
add_test(NAME backend_tests COMMAND backend_tests)
set_tests_properties(backend_tests PROPERTIES LABELS "backend;sc1")
add_executable(backend_model_tests engine/tests/backend_model_tests.c)
target_link_libraries(backend_model_tests PRIVATE tepegoz_engine)
add_test(NAME backend_model_tests COMMAND backend_model_tests)
set_tests_properties(backend_model_tests PROPERTIES
        LABELS "backend;model-operations;sc1")
if (TEPEGOZ_ENABLE_CUDA)
    add_executable(cuda_backend_tests engine/tests/cuda_backend_tests.c)
    target_include_directories(cuda_backend_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/src)
    target_link_libraries(cuda_backend_tests PRIVATE tepegoz_engine)
    add_test(NAME cuda_backend_tests COMMAND cuda_backend_tests)
    set_tests_properties(cuda_backend_tests PROPERTIES LABELS "backend;cuda;sc1")
    add_executable(cuda_model_tests engine/tests/cuda_model_tests.c)
    target_include_directories(cuda_model_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/engine/src)
    target_link_libraries(cuda_model_tests PRIVATE tepegoz_engine)
    add_test(NAME cuda_model_tests COMMAND cuda_model_tests)
    set_tests_properties(cuda_model_tests PROPERTIES
            LABELS "backend;cuda;model-operations;sc1")
endif()
add_executable(tokenizer_tests
        engine/tests/tokenizer_tests.c
        engine/src/ml_tokenizer_test.c
)
target_link_libraries(tokenizer_tests PRIVATE tepegoz_engine)
add_test(NAME tokenizer_tests COMMAND tokenizer_tests)
set_tests_properties(tokenizer_tests PROPERTIES LABELS "tokenizer;tr11")

add_executable(tokenizer_decision engine/tests/tokenizer_decision.c)
target_link_libraries(tokenizer_decision PRIVATE tepegoz_engine)
add_test(NAME tokenizer_decision COMMAND tokenizer_decision)
set_tests_properties(tokenizer_decision PROPERTIES LABELS "tokenizer;decision;tr11")

add_executable(sha256_tests
        engine/tests/sha256_tests.c
        engine/src/ml_sha256_test.c
)
target_link_libraries(sha256_tests PRIVATE tepegoz_engine)
add_test(NAME sha256_tests COMMAND sha256_tests)
set_tests_properties(sha256_tests PROPERTIES LABELS "dataset;hash;tr11")
add_executable(dataset_manifest_tests
        engine/tests/dataset_manifest_tests.c
        engine/src/ml_dataset_manifest_test.c
)
target_link_libraries(dataset_manifest_tests PRIVATE tepegoz_engine)
add_test(NAME dataset_manifest_tests COMMAND dataset_manifest_tests)
set_tests_properties(dataset_manifest_tests PROPERTIES LABELS "dataset;manifest;tr11")
add_executable(dataset_pipeline_tests
        engine/tests/dataset_pipeline_tests.c
        engine/src/ml_dataset_pipeline_test.c
)
target_link_libraries(dataset_pipeline_tests PRIVATE tepegoz_engine)
add_test(NAME dataset_pipeline_tests COMMAND dataset_pipeline_tests)
set_tests_properties(dataset_pipeline_tests PROPERTIES LABELS "dataset;policy;reconciliation;tr11")

add_executable(engine_runner
        tools/runner/main.c
        engine/src/ml_milestone_gate.c
)

target_link_libraries(engine_runner PRIVATE tepegoz_engine)

add_executable(cli_manifest_workflow
        engine/tests/cli_manifest_workflow.c
        engine/tests/ml_test_process.c)
target_link_libraries(cli_manifest_workflow PRIVATE tepegoz_engine)
add_test(NAME cli_manifest_workflow
         COMMAND cli_manifest_workflow $<TARGET_FILE:engine_runner>)
set_tests_properties(cli_manifest_workflow PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        LABELS "cli;dataset;workflow;tr11")

add_executable(tr11_gate
        engine/tests/tr11_gate.c
        engine/tests/ml_test_process.c)
add_executable(tr11_gate_child engine/tests/tr11_gate_child.c)
set_target_properties(tr11_gate_child PROPERTIES OUTPUT_NAME "tr11 child & test")
add_dependencies(tr11_gate engine_smoke tokenizer_tests tokenizer_decision
        sha256_tests dataset_manifest_tests dataset_pipeline_tests
        cli_manifest_workflow engine_runner)
add_test(NAME tr11_gate
         COMMAND tr11_gate
                 $<TARGET_FILE:engine_smoke>
                 $<TARGET_FILE:tokenizer_tests>
                 $<TARGET_FILE:tokenizer_decision>
                 $<TARGET_FILE:sha256_tests>
                 $<TARGET_FILE:dataset_manifest_tests>
                 $<TARGET_FILE:dataset_pipeline_tests>
                 $<TARGET_FILE:cli_manifest_workflow>
                 $<TARGET_FILE:engine_runner>)
set_tests_properties(tr11_gate PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        LABELS "aggregate;tr11")
add_test(NAME tr11_gate_direct_process
         COMMAND tr11_gate
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 "workflow arg & $ space")
set_tests_properties(tr11_gate_direct_process PROPERTIES
        PASS_REGULAR_EXPRESSION "TR11 FINAL RESULT: PASS"
        LABELS "aggregate;process;tr11")
add_test(NAME tr11_gate_child_failure
         COMMAND tr11_gate
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 fail)
set_tests_properties(tr11_gate_child_failure PROPERTIES
        WILL_FAIL TRUE
        FAIL_REGULAR_EXPRESSION "TR11 FINAL RESULT: PASS"
        LABELS "aggregate;process;negative;tr11")
add_test(NAME tr11_gate_abnormal_child
         COMMAND tr11_gate
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 abnormal)
set_tests_properties(tr11_gate_abnormal_child PROPERTIES
        WILL_FAIL TRUE
        FAIL_REGULAR_EXPRESSION "TR11 FINAL RESULT: PASS"
        LABELS "aggregate;process;negative;tr11")
add_test(NAME tr11_gate_start_failure
         COMMAND tr11_gate
                 "${CMAKE_CURRENT_BINARY_DIR}/missing tr11 child & test"
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 $<TARGET_FILE:tr11_gate_child>
                 "workflow arg & $ space")
set_tests_properties(tr11_gate_start_failure PROPERTIES
        WILL_FAIL TRUE
        FAIL_REGULAR_EXPRESSION "TR11 FINAL RESULT: PASS"
        LABELS "aggregate;process;negative;tr11")

# CUDA installs its Windows runtime DLLs below the Toolkit's discovered
# bin directory, which is not necessarily present in a clean shell's PATH.
# Scope the runtime path to CTest children; CPU-only builds never evaluate it.
if (TEPEGOZ_ENABLE_CUDA AND WIN32)
    get_property(TEPEGOZ_REGISTERED_TESTS DIRECTORY PROPERTY TESTS)
    string(REPLACE ";" "\\;" TEPEGOZ_HOST_TEST_PATH "$ENV{PATH}")
    set_tests_properties(${TEPEGOZ_REGISTERED_TESTS} PROPERTIES
            ENVIRONMENT
            "PATH=${TEPEGOZ_CUDA_RUNTIME_DLL_DIR}\\;${TEPEGOZ_CUBLASLT_RUNTIME_DLL_DIR}\\;${TEPEGOZ_HOST_TEST_PATH}")
endif()

# Strict compile settings.
# Warnings become errors so weak C code is caught before later AI modules depend on it.
if (MSVC)
    target_compile_definitions(tepegoz_engine PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(engine_smoke PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(transformer_runtime_runner PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(dataset_close_failure PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(dataset_manifest_tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(dataset_pipeline_tests PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_definitions(cli_manifest_workflow PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(tepegoz_engine PRIVATE
            $<$<COMPILE_LANGUAGE:C>:/W4>
            $<$<COMPILE_LANGUAGE:C>:/WX>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/WX>)
    target_compile_options(engine_smoke PRIVATE /W4 /WX)
    target_compile_options(engine_runner PRIVATE /W4 /WX)
    target_compile_options(dataset_close_failure PRIVATE /W4 /WX)
    target_compile_options(review_regressions PRIVATE /W4 /WX)
    target_compile_options(scale_accounting_tests PRIVATE /W4 /WX)
    target_compile_definitions(scale_profiler PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(scale_profiler PRIVATE /W4 /WX)
    target_compile_options(scale_memory_report PRIVATE /W4 /WX)
    target_compile_options(backend_tests PRIVATE /W4 /WX)
    target_compile_options(backend_model_tests PRIVATE /W4 /WX)
    if (TEPEGOZ_ENABLE_CUDA)
        target_compile_options(cuda_backend_tests PRIVATE /W4 /WX)
        target_compile_options(cuda_model_tests PRIVATE /W4 /WX)
    endif()
    target_compile_options(tokenizer_tests PRIVATE /W4 /WX)
    target_compile_options(tokenizer_decision PRIVATE /W4 /WX)
    target_compile_options(sha256_tests PRIVATE /W4 /WX)
    target_compile_options(dataset_manifest_tests PRIVATE /W4 /WX)
    target_compile_options(dataset_pipeline_tests PRIVATE /W4 /WX)
    target_compile_options(cli_manifest_workflow PRIVATE /W4 /WX)
    target_compile_options(tr11_gate PRIVATE /W4 /WX)
    target_compile_options(tr11_gate_child PRIVATE /W4 /WX)
    target_compile_options(transformer_runtime_runner PRIVATE /W4 /WX)
else()
    target_compile_options(tepegoz_engine PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-Wall>
            $<$<COMPILE_LANGUAGE:C>:-Wextra>
            $<$<COMPILE_LANGUAGE:C>:-Wpedantic>
            $<$<COMPILE_LANGUAGE:C>:-Werror>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wextra>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wpedantic>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Werror>)
    target_compile_options(engine_smoke PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(engine_runner PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(dataset_close_failure PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(review_regressions PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(scale_accounting_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(scale_profiler PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(scale_memory_report PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(backend_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(backend_model_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    if (TEPEGOZ_ENABLE_CUDA)
        target_compile_options(cuda_backend_tests PRIVATE
                -Wall -Wextra -Wpedantic -Werror)
        target_compile_options(cuda_model_tests PRIVATE
                -Wall -Wextra -Wpedantic -Werror)
    endif()
    target_compile_options(tokenizer_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(tokenizer_decision PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(sha256_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(dataset_manifest_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(dataset_pipeline_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(cli_manifest_workflow PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(tr11_gate PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(tr11_gate_child PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_compile_options(transformer_runtime_runner PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()
