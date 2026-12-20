# zprt sources are used in place, from the c/ and models/ folders of the repository.
get_filename_component(ZP_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

idf_component_register(
    SRCS "main.c" "selftest_runner.c" "${ZP_ROOT}/c/zprt.c"
    INCLUDE_DIRS "."
    PRIV_INCLUDE_DIRS "${ZP_ROOT}/c" "${ZP_ROOT}/c/examples" "${ZP_ROOT}/models"
    PRIV_REQUIRES esp_timer esp_hw_support heap spi_flash)

# Limits: hop and look-ahead up to 128 (configurations lpctiny-D128 and zir-L128), 5
# sections, default LPC limits (order 32, window 2048, horizon 1024), one LPC scratch for
# both channels. The LPC analysis stays in float (no ZP_LPC_DOUBLE: the LX7 has no double FPU).
# -O3 as on the other platforms; -fno-tree-loop-distribute-patterns as on the Daisy Seed.
target_compile_options(${COMPONENT_LIB} PRIVATE
    -O3 -fno-tree-loop-distribute-patterns
    -DZP_MAX_HOP=128 -DZP_MAX_LOOKAHEAD=128 -DZP_MAX_SECTIONS=5 -DZP_SHARED_WORK=1)

# Two builds (use separate build folders):
#   idf.py build
#       every configuration except nn, modes ref / mono / stereo (two instances)
#   idf.py -B build_nn -DZP_NN=1 build
#       nn only (ref / mono), one instance, model copied to internal RAM. The Psi table then
#       covers horizons up to 512 (RAM), so nn (horizon 1024) uses the cascades.
# Further options (idf.py -D..., then "idf.py fullclean" when you change them):
#   -DZP_NN_IN_FLASH=1    keep the model in flash instead of copying it to internal RAM
#   -DZP_DESIGN_FLOAT=1   filter design in float (faster set-up)
#   -DZP_NO_FMA=1         no fused multiply-add (-ffp-contract=off): checksum cross-check only,
#                         not for timing
if(ZP_NN)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ZP_WITH_MODEL ZP_PSI_HORIZON=512)
else()
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ZP_ENABLE_NN=0)
endif()
# Worst-case test: idf.py -B build_wcet -DZP_WCET=1 -p PORT build flash monitor
# (every hop timed, 48 s of stereo per configuration)
if(ZP_WCET)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ZP_RUN_WCET ZP_ENABLE_SPREAD=1)
endif()
if(ZP_NN_IN_FLASH)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ZP_NN_IN_FLASH=1)
else()
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ZP_NN_IN_FLASH=0)
endif()
if(ZP_DESIGN_FLOAT)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ZP_DESIGN_FLOAT)
endif()
if(ZP_NO_FMA)
    target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off)
endif()
