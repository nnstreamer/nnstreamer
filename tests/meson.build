# Build nnstreamer subplugins and apps for test cases
subdir('nnstreamer_example')

# Set unittest install dir
unittest_install_dir = join_paths(unittest_base_dir, 'tests')

# Build and copy exe for ssat
copy = find_program('cp', required: true)
libpng_dep = dependency('libpng', required: false)
if libpng_dep.found()
  b2p = executable('bmp2png',
    'bmp2png.c',
    dependencies: libpng_dep,
    install: get_option('install-test'),
    install_dir: unittest_install_dir
  )

  custom_target('copy-bmp2png',
    input: b2p,
    output: 'b2p',
    depends: b2p,
    command: [copy, '@INPUT@', '@CURRENT_SOURCE_DIR@'],
    build_by_default: true,
    build_always_stale: true,
  )
endif

# Shared library of internal APIs for nnstreamer-test
unittest_util_shared = shared_library('nnstreamer_unittest_util',
  join_paths(meson.current_source_dir(), 'unittest_util.c'),
  dependencies: nnstreamer_dep,
  include_directories: nnstreamer_inc,
  install: get_option('install-test'),
  install_dir: nnstreamer_libdir
)
unittest_util_dep = declare_dependency(link_with: unittest_util_shared,
  dependencies: nnstreamer_dep,
  compile_args: ['-DFAKEDLOG=1'],
  include_directories: include_directories('.')
)

# ssat repo_dynamic
subdir('nnstreamer_repo_dynamicity')

# HailoRT sub-plugin on a mock of HailoRT. It is a C++ class sub-plugin.
if get_option('enable-filter-cpp-class')
  subdir('nnstreamer_filter_hailort')
endif

# QNN sub-plugin on a mock QNN backend and model. It is a C++ class sub-plugin.
if get_option('enable-filter-cpp-class')
  subdir('nnstreamer_filter_qnn')
endif

# llama2c sub-plugin on a mock llama2c. It is a C++ class sub-plugin.
if get_option('enable-filter-cpp-class')
  subdir('nnstreamer_filter_llama2c')
endif

# trix-engine sub-plugin on a mock npu-engine. It is a C++ class sub-plugin.
if get_option('enable-filter-cpp-class')
  subdir('nnstreamer_filter_trix_engine')
endif

# filter_reload (Currently, the reload test for tensor filter requires tflite)
if tflite2_support_is_available
  subdir('nnstreamer_filter_reload')
endif

# gtest
gtest_dep = dependency('gtest', required: false)
if gtest_dep.found()
  gtest_compile_args = ['-Wno-unused-parameter', '-Wno-missing-field-initializers', '-Wno-format-nonliteral']
  if cc.get_id() == 'clang' and cxx.get_id() == 'clang'
    gtest_compile_args += '-Wno-uninitialized'
    gtest_compile_args += '-Wno-format-nonliteral'
    gtest_compile_args += '-Wno-deprecated-copy'
  else
    gtest_compile_args += '-Wno-maybe-uninitialized'
  endif

  gtest_compile_args = cxx.get_supported_arguments(gtest_compile_args)
  lesser_code_quality_accepted_for_unittest_code = declare_dependency(compile_args: gtest_compile_args)

  nnstreamer_unittest_deps = [
    unittest_util_dep,
    glib_dep,
    gst_dep,
    gst_app_dep,
    gst_check_dep,
    gtest_dep,
    lesser_code_quality_accepted_for_unittest_code
  ]

  # Run unittest_common
  unittest_common = executable('unittest_common',
    join_paths('common', 'unittest_common.cc'),
    dependencies: [nnstreamer_unittest_deps, libdl_dep],
    install: get_option('install-test'),
    install_dir: unittest_install_dir
  )

  test('unittest_common', unittest_common, env: testenv)

  # Run unittest_subplugin
  unittest_subplugin = executable('unittest_subplugin',
    join_paths('nnstreamer_subplugin', 'unittest_subplugin.cc'),
    dependencies: [nnstreamer_unittest_deps, libdl_dep],
    install: get_option('install-test'),
    install_dir: unittest_install_dir
  )

  test('unittest_subplugin', unittest_subplugin, env: testenv)

  # Run unittest_conf
  unittest_conf = executable('unittest_conf',
    join_paths('nnstreamer_conf', 'unittest_conf.cc'),
    dependencies: [nnstreamer_unittest_deps, libdl_dep],
    install: get_option('install-test'),
    install_dir: unittest_install_dir
  )

  test('unittest_conf', unittest_conf, env: testenv)

  # Run unittest_sink
  gst18_dep = dependency('gstreamer-' + gst_api_version, version : '>=1.8', required : false)
  if gst18_dep.found()
    unittest_sink = executable('unittest_sink',
      join_paths('nnstreamer_sink', 'unittest_sink.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_sink', unittest_sink, timeout: 120, env: testenv)

    # RUN unittest_tensor_region
    unittest_tensor_region = executable('unittest_tensor_region',
      join_paths('nnstreamer_decoder_tensor_region', 'unittest_tensor_region.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_tensor_region', unittest_tensor_region, env: testenv)

    # RUN unittest_decoder_boundingbox
    unittest_decoder_boundingbox = executable('unittest_decoder_boundingbox',
      join_paths('nnstreamer_decoder_boundingbox', 'unittest_decoder_boundingbox.cc'),
      dependencies: [nnstreamer_unittest_deps, nnstreamer_internal_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_decoder_boundingbox', unittest_decoder_boundingbox, env: testenv)

    # RUN unittest_decoder_pose
    unittest_decoder_pose = executable('unittest_decoder_pose',
      join_paths('nnstreamer_decoder_pose', 'unittest_decoder_pose.cc'),
      dependencies: [nnstreamer_unittest_deps, nnstreamer_internal_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_decoder_pose', unittest_decoder_pose, env: testenv)

    # RUN unittest_decoder_direct_video
    unittest_decoder_direct_video = executable('unittest_decoder_direct_video',
      join_paths('nnstreamer_decoder', 'unittest_decoder_direct_video.cc'),
      dependencies: [nnstreamer_unittest_deps, gst_base_dep, gst_video_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_decoder_direct_video', unittest_decoder_direct_video, env: testenv)

    # RUN unittest_decoder_image_segment
    unittest_decoder_image_segment = executable('unittest_decoder_image_segment',
      join_paths('nnstreamer_decoder_image_segment', 'unittest_decoder_image_segment.cc'),
      dependencies: [nnstreamer_unittest_deps, nnstreamer_internal_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_decoder_image_segment', unittest_decoder_image_segment, env: testenv)

    # RUN unittest_decoder_image_labeling
    unittest_decoder_image_labeling = executable('unittest_decoder_image_labeling',
      join_paths('nnstreamer_decoder_image_labeling', 'unittest_decoder_image_labeling.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_decoder_image_labeling', unittest_decoder_image_labeling, env: testenv)

    # RUN unittest_decoder_plugin_data
    unittest_decoder_plugin_data = executable('unittest_decoder_plugin_data',
      join_paths('nnstreamer_decoder', 'unittest_decoder_plugin_data.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_decoder_plugin_data', unittest_decoder_plugin_data, timeout: 120, env: testenv)

    # RUN unittest_decoder_octet_stream
    unittest_decoder_octet_stream = executable('unittest_decoder_octet_stream',
      join_paths('nnstreamer_decoder', 'unittest_decoder_octet_stream.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )
    test('unittest_decoder_octet_stream', unittest_decoder_octet_stream, env: testenv)

    # Run unittest_plugins
    unittest_plugins = executable('unittest_plugins',
      join_paths('nnstreamer_plugins', 'unittest_plugins.cc'),
      dependencies: [nnstreamer_unittest_deps, nnstreamer_internal_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_plugins', unittest_plugins, timeout: 120, env: testenv)

    # Executable symbol interposition observes GLib allocations on Linux only.
    sparse_allocation_observer = host_machine.system() == 'linux'
    # Run unittest_sparse
    unittest_sparse = executable('unittest_sparse',
      join_paths('nnstreamer_sparse', 'unittest_sparse.cc'),
      dependencies: [nnstreamer_unittest_deps, nnstreamer_internal_deps, libdl_dep],
      cpp_args: sparse_allocation_observer ? ['-DNNSTREAMER_TEST_ALLOC_OBSERVER'] : [],
      export_dynamic: sparse_allocation_observer,
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_sparse', unittest_sparse, env: testenv)

    # Run unittest_watchdog
    unittest_watchdog = executable('unittest_watchdog',
      join_paths('nnstreamer_watchdog', 'unittest_watchdog.cc'),
      dependencies: [nnstreamer_unittest_deps, libdl_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_watchdog', unittest_watchdog, env: testenv)

    # Run unittest_if
    unittest_if = executable('unittest_if',
      join_paths('nnstreamer_if', 'unittest_if.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_if', unittest_if, env: testenv)

    # Run unittest_aggregator
    unittest_aggregator = executable('unittest_aggregator',
      join_paths('nnstreamer_aggregator', 'unittest_aggregator.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_aggregator', unittest_aggregator, env: testenv)

    # Run unittest_demux
    unittest_demux = executable('unittest_demux',
      join_paths('nnstreamer_demux', 'unittest_demux.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_demux', unittest_demux, env: testenv)

    # Run unittest_merge
    unittest_merge = executable('unittest_merge',
      join_paths('nnstreamer_merge', 'unittest_merge.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_merge', unittest_merge, timeout: 240, env: testenv)

    # Run unittest_mux
    unittest_mux = executable('unittest_mux',
      join_paths('nnstreamer_mux', 'unittest_mux.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_mux', unittest_mux, env: testenv)

    # Run unittest_repo
    unittest_repo = executable('unittest_repo',
      join_paths('nnstreamer_repo', 'unittest_repo.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_repo', unittest_repo, timeout: 60, env: testenv)

    # Run unittest_rate
    unittest_rate = executable('unittest_rate',
      join_paths('nnstreamer_rate', 'unittest_rate.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_rate', unittest_rate, env: testenv)

    # Run unittest_debug
    unittest_debug = executable('unittest_debug',
      join_paths('nnstreamer_debug', 'unittest_debug.cc'),
      dependencies: [nnstreamer_unittest_deps, nnstreamer_internal_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_debug', unittest_debug, env: testenv)

    # Run unittest_latency
    unittest_latency = executable('unittest_latency',
      join_paths('nnstreamer_latency', 'unittest_latency.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_latency', unittest_latency, env: testenv)

    # Run unittest_filter_event
    unittest_filter_event = executable('unittest_filter_event',
      join_paths('nnstreamer_filter_event', 'unittest_filter_event.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_event', unittest_filter_event, env: testenv)

    # Run unittest_filter_common
    unittest_filter_common = executable('unittest_filter_common',
      join_paths('nnstreamer_filter_common', 'unittest_filter_common.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_common', unittest_filter_common, env: testenv)

    # Run unittest_filter_single
    unittest_filter_single = executable('unittest_filter_single',
      join_paths('nnstreamer_filter_single', 'unittest_filter_single.cc'),
      dependencies: [nnstreamer_single_dep, gtest_dep, lesser_code_quality_accepted_for_unittest_code],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_single', unittest_filter_single, env: testenv)

    # Run unittest_join
    unittest_join = executable('unittest_join',
      join_paths('gstreamer_join', 'unittest_join.cc'),
      dependencies: [nnstreamer_unittest_deps, join_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    # join.padReleaseWhileStreaming has to win a race to be conclusive, so it
    # runs on its own rather than competing with the rest of the suite.
    test('unittest_join', unittest_join, env: testenv, is_parallel: false, timeout: 120)

    # Run unittest_mqtt
    if mqtt_support_is_available
      unittest_mqtt_w_helper = executable('unittest_mqtt_w_helper',
          join_paths('gstreamer_mqtt', 'unittest_mqtt_w_helper.cc'),
          dependencies: [gstmqtt_dep, nnstreamer_unittest_deps],
          install: get_option('install-test'),
          install_dir: unittest_install_dir)

      test('unittest_mqtt_w_helper', unittest_mqtt_w_helper, timeout: 180, env: testenv)

      unittest_mqtt_src = executable('unittest_mqtt_src',
          join_paths('gstreamer_mqtt', 'unittest_mqtt_src.cc'),
          dependencies: [gstmqtt_dep, nnstreamer_unittest_deps],
          install: get_option('install-test'),
          install_dir: unittest_install_dir)

      test('unittest_mqtt_src', unittest_mqtt_src, timeout: 120, env: testenv)

      unittest_mqtt = executable('unittest_mqtt',
          join_paths('gstreamer_mqtt', 'unittest_mqtt.cc'),
          dependencies: [nnstreamer_unittest_deps],
          install: get_option('install-test'),
          install_dir: unittest_install_dir)

      test('unittest_mqtt', unittest_mqtt, timeout: 180, env: testenv)

      # ntp util test. Its mocks replace libc and ntputil symbols that
      # libgstmqtt calls, which needs ELF symbol interposition. -Bsymbolic
      # (e.g., Debian's -Wl,-Bsymbolic-functions) binds the ntputil ones
      # inside the library.
      ntp_util_mockable = host_machine.system() == 'linux'
      foreach arg : get_option('c_link_args')
        if arg.contains('-Bsymbolic')
          ntp_util_mockable = false
        endif
      endforeach
      gmock_dep = dependency('gmock', required: false)
      if gmock_dep.found() and ntp_util_mockable
        gstreamer_ntp_util_mock = executable('unittest_ntp_util',
            join_paths('gstreamer_mqtt', 'unittest_ntp_util_mock.cc'),
            dependencies: [nnstreamer_unittest_deps, gmock_dep, gstmqtt_dep],
            install: get_option('install-test'),
            install_dir: unittest_install_dir)

        test('gstreamer_ntp_util_mock', gstreamer_ntp_util_mock, env: testenv)
      elif gmock_dep.found()
        message('unittest_ntp_util is not built: its mocks need ELF symbol interposition without -Bsymbolic.')
      endif
    endif

    # Run unittest_src_iio
    if tensor_src_iio_build
      unittest_src_iio = executable('unittest_src_iio',
        join_paths('nnstreamer_source', 'unittest_src_iio.cc'),
        dependencies: [nnstreamer_unittest_deps],
        install: get_option('install-test'),
        install_dir: unittest_install_dir
      )

      test('unittest_src_iio', unittest_src_iio, timeout: 120, env: testenv)
    endif

    # Run unittest_converter
    if flatbuf_support_is_available and have_python3
      unittest_converter = executable('unittest_converter',
        join_paths('nnstreamer_converter', 'unittest_converter.cc'),
        dependencies: [nnstreamer_unittest_deps, flatbuf_dep, nnstreamer_python3_helper_dep],
        install: get_option('install-test'),
        install_rpath: nnstreamer_python3_install_rpath,
        install_dir: unittest_install_dir
      )

      test('unittest_converter', unittest_converter, env: testenv)
    endif

    unittest_converter_timestamp = executable('unittest_converter_timestamp',
      join_paths('nnstreamer_converter', 'unittest_converter_timestamp.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_converter_timestamp', unittest_converter_timestamp, timeout: 120, env: testenv)

    unittest_converter_config = executable('unittest_converter_config',
      join_paths('nnstreamer_converter', 'unittest_converter_config.cc'),
      dependencies: [nnstreamer_unittest_deps, libdl_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_converter_config', unittest_converter_config, env: testenv)

    unittest_filter_custom = executable('unittest_filter_custom',
      join_paths('nnstreamer_filter_custom', 'unittest_filter_custom.cc'),
      dependencies: [nnstreamer_unittest_deps, libdl_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_custom', unittest_filter_custom, timeout: 120, env: testenv)
  endif

  # Armnn unittest
  if armnn_support_is_available
    unittest_filter_armnn = executable('unittest_filter_armnn',
      join_paths('nnstreamer_filter_armnn', 'unittest_filter_armnn.cc'),
      dependencies: [nnstreamer_unittest_deps, armnn_plugin_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_armnn', unittest_filter_armnn, timeout: 120, env: testenv)
  endif

  # Lua unittest
  if lua_support_is_available
    unittest_filter_lua = executable('unittest_filter_lua',
      join_paths('nnstreamer_filter_lua', 'unittest_filter_lua.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_lua', unittest_filter_lua, env: testenv)
  endif

  # SNPE unittest
  if snpe_support_is_available
    unittest_filter_snpe = executable('unittest_filter_snpe',
      join_paths('nnstreamer_filter_snpe', 'unittest_filter_snpe.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_snpe', unittest_filter_snpe, env: testenv)
  endif

  # SNPE sub-plugin unit tests on a mock of the SNPE SDK. The two sub-plugin
  # sources need the proprietary SDK, which no CI job has, so they are built
  # here against tests/nnstreamer_filter_snpe/mock instead and exercised by the
  # cases of unittest_filter_snpe.cc plus the error paths of the mock tests.
  # They are not installed: the .dlc files they read are installed only when
  # tensor_filter_ext_enabled holds, which no SNPE build implies.
  snpe_mock_dir = join_paths('nnstreamer_filter_snpe', 'mock')
  snpe_subplugin_dir = join_paths('..', 'ext', 'nnstreamer', 'tensor_filter')
  snpe_mock_common_sources = [
    join_paths(snpe_mock_dir, 'snpe_mock_common.cc'),
    join_paths('nnstreamer_filter_snpe', 'unittest_filter_snpe.cc')
  ]

  # The mock ledger tells a leaked GLib string from a released one by
  # interposing the allocators the sub-plugins use, which needs the GNU linker.
  snpe_mock_wrap_args = []
  foreach snpe_wrapped_symbol : ['g_strsplit', 'g_strjoinv', 'g_strdup', 'g_strfreev', 'g_free', 'gst_tensors_info_free']
    snpe_mock_wrap_args += '-Wl,--wrap=' + snpe_wrapped_symbol
  endforeach
  snpe_mock_ledger_args = []
  if host_machine.system() != 'linux' or not cxx.has_multi_link_arguments(snpe_mock_wrap_args)
    snpe_mock_wrap_args = []
  else
    snpe_mock_ledger_args = ['-DSNPE_MOCK_LEDGER=1']
  endif

  unittest_filter_snpe_mock_v2 = executable('unittest_filter_snpe_mock_v2',
    snpe_mock_common_sources + [
      join_paths(snpe_mock_dir, 'snpe_mock_v2.cc'),
      join_paths('nnstreamer_filter_snpe', 'unittest_filter_snpe_mock_v2.cc'),
      join_paths(snpe_subplugin_dir, 'tensor_filter_snpe.cc')
    ],
    dependencies: [nnstreamer_unittest_deps, nnstreamer_single_dep],
    include_directories: include_directories(join_paths(snpe_mock_dir, 'v2')),
    cpp_args: ['-USNPE_VERSION_MAJOR', '-DSNPE_VERSION_MAJOR=2'] + snpe_mock_ledger_args,
    link_args: snpe_mock_wrap_args,
    install: false
  )

  test('unittest_filter_snpe_mock_v2', unittest_filter_snpe_mock_v2, env: testenv)

  unittest_filter_snpe_mock_v1 = executable('unittest_filter_snpe_mock_v1',
    snpe_mock_common_sources + [
      join_paths(snpe_mock_dir, 'snpe_mock_v1.cc'),
      join_paths('nnstreamer_filter_snpe', 'unittest_filter_snpe_mock_v1.cc'),
      join_paths(snpe_subplugin_dir, 'tensor_filter_snpe_v1.cc')
    ],
    dependencies: [nnstreamer_unittest_deps, nnstreamer_single_dep],
    include_directories: include_directories(join_paths(snpe_mock_dir, 'v1')),
    cpp_args: ['-USNPE_VERSION_MAJOR', '-DSNPE_VERSION_MAJOR=1'] + snpe_mock_ledger_args,
    link_args: snpe_mock_wrap_args,
    install: false
  )

  test('unittest_filter_snpe_mock_v1', unittest_filter_snpe_mock_v1, env: testenv)

  # HailoRT sub-plugin unit tests on the mock of tests/nnstreamer_filter_hailort.
  # Declared here so that the binary lands in build/tests, where the GBS and
  # valgrind jobs run every unit test.
  if get_option('enable-filter-cpp-class')
    unittest_filter_hailort = executable('unittest_filter_hailort',
      [join_paths('nnstreamer_filter_hailort', 'unittest_filter_hailort.cc'), hailort_subplugin_src],
      dependencies: [nnstreamer_unittest_deps, nnstreamer_single_dep, hailort_mock_dep],
      install: false
    )

    test('unittest_filter_hailort', unittest_filter_hailort, env: testenv)
  endif

  # QNN sub-plugin unit tests on the mock of tests/nnstreamer_filter_qnn,
  # declared here for the same reason as the HailoRT ones.
  if get_option('enable-filter-cpp-class')
    qnn_subplugin_args = []
    if cxx.has_argument('-Wno-missing-braces')
      qnn_subplugin_args += '-Wno-missing-braces'
    endif
    unittest_filter_qnn = executable('unittest_filter_qnn',
      [join_paths('nnstreamer_filter_qnn', 'unittest_filter_qnn.cc'), qnn_subplugin_src],
      dependencies: [nnstreamer_unittest_deps, nnstreamer_single_dep, gmodule_dep, qnn_mock_dep],
      cpp_args: qnn_subplugin_args,
      install: false
    )

    test('unittest_filter_qnn', unittest_filter_qnn, env: testenv)
  endif

  # llama2c sub-plugin unit tests on the mock of tests/nnstreamer_filter_llama2c,
  # declared here for the same reason as the HailoRT ones.
  if get_option('enable-filter-cpp-class')
    unittest_filter_llama2c = executable('unittest_filter_llama2c',
      [join_paths('nnstreamer_filter_llama2c', 'unittest_filter_llama2c.cc'), llama2c_subplugin_src],
      dependencies: [nnstreamer_unittest_deps, nnstreamer_single_dep, llama2c_mock_dep],
      install: false
    )

    test('unittest_filter_llama2c', unittest_filter_llama2c, env: testenv)
  endif

  # trix-engine sub-plugin unit tests on the mock of
  # tests/nnstreamer_filter_trix_engine, declared here for the same reason as
  # the HailoRT ones.
  if get_option('enable-filter-cpp-class')
    unittest_filter_trix_engine = executable('unittest_filter_trix_engine',
      [join_paths('nnstreamer_filter_trix_engine', 'unittest_filter_trix_engine.cc'), trix_subplugin_src],
      dependencies: [nnstreamer_unittest_deps, nnstreamer_single_dep, trix_mock_dep],
      install: false
    )

    test('unittest_filter_trix_engine', unittest_filter_trix_engine, env: testenv)
  endif

  # Tizen HAL sub-plugins on a mock of the HAL ML API. They build only with
  # tizen-hal-support, so the sources are compiled here against the mock.
  if get_option('enable-filter-cpp-class')
    tizen_hal_subplugin_dir = join_paths('..', 'ext', 'nnstreamer', 'tensor_filter')
    unittest_filter_tizen_hal = executable('unittest_filter_tizen_hal',
      [join_paths('nnstreamer_filter_tizen_hal', 'unittest_filter_tizen_hal.cc'),
        join_paths(tizen_hal_subplugin_dir, 'tensor_filter_tizen_hal.cc'),
        join_paths(tizen_hal_subplugin_dir, 'tensor_filter_tizen_hal_snpe.cc'),
        join_paths(tizen_hal_subplugin_dir, 'tensor_filter_tizen_hal_vivante.cc')],
      dependencies: [nnstreamer_unittest_deps, nnstreamer_single_dep],
      include_directories: include_directories(join_paths('nnstreamer_filter_tizen_hal', 'mock')),
      install: false
    )

    test('unittest_filter_tizen_hal', unittest_filter_tizen_hal, env: testenv)
  endif

  # tensorflow2-lite unittest
  if tflite2_support_is_available
    foreach missing : ['create', 'destroy']
      shared_library('nnstreamer_unittest_tflite_no_@0@_delegate'.format(missing),
        join_paths('nnstreamer_filter_tensorflow2_lite', 'tflite_partial_delegate.cc'),
        dependencies: [tflite2_support_deps, tflite2_extra_dep],
        cpp_args: missing == 'create' ? ['-DPARTIAL_DELEGATE_NO_CREATE'] : [],
        install: get_option('install-test'),
        install_dir: unittest_install_dir
      )
    endforeach

    shared_library('nnstreamer_unittest_tflite_lifetime_delegate',
      join_paths('nnstreamer_filter_tensorflow2_lite', 'tflite_lifetime_delegate.cc'),
      dependencies: [tflite2_support_deps, tflite2_extra_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    shared_library('nnstreamer_unittest_tflite_custom_op',
      join_paths('nnstreamer_filter_tensorflow2_lite', 'tflite_custom_op.cc'),
      dependencies: [tflite2_support_deps, tflite2_extra_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    unittest_filter_tensorflow2_lite = executable('unittest_filter_tensorflow2_lite',
      join_paths('nnstreamer_filter_tensorflow2_lite', 'unittest_filter_tensorflow2_lite.cc'),
      dependencies: [nnstreamer_unittest_deps, libdl_dep, tflite2_extra_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_tensorflow2_lite', unittest_filter_tensorflow2_lite,
      timeout: 120, env: testenv)
  endif

  if have_python3
    unittest_filter_python3 = executable('unittest_filter_python3',
      join_paths('nnstreamer_filter_python3', 'unittest_filter_python3.cc'),
      dependencies: [nnstreamer_unittest_deps, libdl_dep, python3_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_python3', unittest_filter_python3, env: testenv)

    unittest_decoder_python3 = executable('unittest_decoder_python3',
      join_paths('nnstreamer_decoder_python3', 'unittest_decoder_python3.cc'),
      dependencies: [nnstreamer_unittest_deps, python3_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_decoder_python3', unittest_decoder_python3, env: testenv)
  endif

  # Run unittest_decoder
  if flatbuf_support_is_available
    unittest_decoder = executable('unittest_decoder',
      join_paths('nnstreamer_decoder', 'unittest_decoder.cc'),
      dependencies: [nnstreamer_unittest_deps, flatbuf_dep],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_decoder', unittest_decoder, env: testenv)
  endif

  # Run unittest_converter_serialized
  if flatbuf_support_is_available or protobuf_support_is_available
    converter_serialized_deps = [nnstreamer_unittest_deps, nnstreamer_internal_deps]
    if flatbuf_support_is_available
      converter_serialized_deps += flatbuf_util_dep
    endif
    if protobuf_support_is_available
      converter_serialized_deps += protobuf_util_dep
    endif

    unittest_converter_serialized = executable('unittest_converter_serialized',
      join_paths('nnstreamer_converter_serialized', 'unittest_converter_serialized.cc'),
      dependencies: converter_serialized_deps,
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_converter_serialized', unittest_converter_serialized, env: testenv)
  endif

  # gRPC unittest
  if grpc_support_is_available
    unittest_grpc_src = [join_paths('nnstreamer_grpc', 'unittest_grpc.cc')]
    unittest_grpc_deps = [nnstreamer_unittest_deps, gmodule_dep]
    if protobuf_support_is_available
      unittest_grpc_src += grpc_pb_gen_src
      unittest_grpc_deps += [grpc_support_deps, protobuf_util_dep]
    endif
    if flatbuf_support_is_available
      unittest_grpc_src += grpc_fb_gen_src
      unittest_grpc_deps += [grpc_support_deps, flatbuf_dep]
    endif

    # the element headers are needed to check what the elements hold
    unittest_grpc_inc = include_directories(
      join_paths('..', 'ext', 'nnstreamer', 'extra'),
      join_paths('..', 'ext', 'nnstreamer', 'tensor_sink'),
      join_paths('..', 'ext', 'nnstreamer', 'tensor_source'))

    unittest_grpc = executable('unittest_grpc',
      unittest_grpc_src,
      include_directories: unittest_grpc_inc,
      dependencies: unittest_grpc_deps,
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_grpc', unittest_grpc, timeout: 120, env: testenv)
  endif

  # Tizen sensor-src
  if get_option('enable-tizen-sensor')
    subdir('tizen_sensor')
  endif

  # Tensor filter extensions basic test cases
  subdir('nnstreamer_filter_extensions_common')

  # Vivante sub-plugin, built against a mock of its proprietary SDK
  subdir('nnstreamer_filter_vivante')

  # PyTorch sub-plugin, built against a mock of LibTorch where LibTorch is absent
  if not pytorch_support_is_available and get_option('enable-filter-cpp-class')
    subdir('nnstreamer_filter_pytorch')
  endif

  # PyTorch sub-plugin on the real LibTorch, which scripts its models itself
  if pytorch_support_is_available
    unittest_filter_pytorch = executable('unittest_filter_pytorch',
      join_paths('nnstreamer_filter_pytorch', 'unittest_filter_pytorch.cc'),
      dependencies: [nnstreamer_unittest_deps, pytorch_support_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_pytorch', unittest_filter_pytorch, timeout: 120, env: testenv)
  endif

  # Tizen NNFW runtime
  if nnfw_runtime_support_is_available
    subdir('tizen_nnfw_runtime')
  endif

  if (tflite_support_is_available or tflite2_support_is_available) and get_option('enable-edgetpu')
    subdir('nnstreamer_filter_edgetpu')
  endif

  if mvncsdk2_support_is_available
    subdir('nnstreamer_filter_mvncsdk2')
  endif

  if tvm_support_is_available
    subdir('nnstreamer_filter_tvm')
  endif

  if get_option('enable-cppfilter')
    subdir('cpp_methods')
  endif

  if get_option('enable-openvino')
    subdir('nnstreamer_filter_openvino')
  endif

  if mxnet_support_is_available
    subdir('nnstreamer_filter_mxnet')
  endif

  if nnstreamer_edge_support_is_available
    subdir('nnstreamer_edge')
  endif

  if tflite_support_is_available or tflite2_support_is_available
    # framework=tensorflow-lite picks tensorflow2-lite first, so its delegates apply
    shared_model_args = []
    if tflite2_support_is_available
      if tflite2_compile_args.contains('-DTFLITE_XNNPACK_DELEGATE_SUPPORTED')
        shared_model_args += '-DTFLITE_XNNPACK_DELEGATE_SUPPORTED'
      endif
    endif

    unittest_filter_shared_model = executable('unittest_filter_shared_model',
      join_paths('nnstreamer_filter_shared_model', 'unittest_filter_shared_model.cc'),
      dependencies: [nnstreamer_unittest_deps, unittest_util_dep],
      cpp_args: shared_model_args,
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_shared_model', unittest_filter_shared_model, timeout: 30, env: testenv)
  endif

  if datarepo_support_is_available
    subdir('nnstreamer_datarepo')
  endif

  if ml_agent_support_is_available
    ml_agent_lib_common_objs = nnstreamer_single_lib.extract_objects('ml_agent.c')

    lib_mlagent_mock = static_library('mock_mlagentmock',
      join_paths('unittest_mlagent', 'mock_mlagent.cc'),
      dependencies: [glib_dep, json_glib_dep],
      include_directories: nnstreamer_inc,
      install: get_option('install-test'),
      install_dir: nnstreamer_libdir
    )

    whole_dep = declare_dependency(link_whole: lib_mlagent_mock)

    filter_mlagent = executable('unittest_mlagent',
      join_paths('unittest_mlagent', 'unittest_mlagent.cc'),
      objects:ml_agent_lib_common_objs,
      dependencies: [nnstreamer_unittest_deps, nnstreamer_internal_deps, whole_dep],
    )
  endif

  # ONNXRUNTIME unittest
  if onnxruntime_support_is_available
    unittest_filter_onnxruntime = executable('unittest_filter_onnxruntime',
      join_paths('nnstreamer_filter_onnxruntime', 'unittest_filter_onnxruntime.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_onnxruntime', unittest_filter_onnxruntime, timeout: 120, env: testenv)
  endif

  # ncnn unittest
  if ncnn_support_is_available
    unittest_filter_ncnn = executable('unittest_filter_ncnn',
      join_paths('nnstreamer_filter_ncnn', 'unittest_filter_ncnn.cc'),
      dependencies: [nnstreamer_unittest_deps, ncnn_support_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_ncnn', unittest_filter_ncnn, timeout: 60, env: testenv)
  endif

  # LiteRT unittest
  if litert_support_is_available
    # Executable symbol interposition counts LiteRT tensor buffer wraps on Linux only.
    litert_wrap_observer = host_machine.system() == 'linux'
    unittest_filter_litert = executable('unittest_filter_litert',
      join_paths('nnstreamer_filter_litert', 'unittest_filter_litert.cc'),
      dependencies: [nnstreamer_unittest_deps, thread_dep, libdl_dep],
      cpp_args: litert_wrap_observer ? ['-DNNSTREAMER_TEST_LITERT_WRAP_OBSERVER'] : [],
      export_dynamic: litert_wrap_observer,
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_litert', unittest_filter_litert, timeout: 120, env: testenv)
  endif

  # LLAMACPP unittest
  if llamacpp_support_is_available
    unittest_filter_llamacpp = executable('unittest_filter_llamacpp',
      join_paths('nnstreamer_filter_llamacpp', 'unittest_filter_llamacpp.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_llamacpp', unittest_filter_llamacpp, timeout: 60, env: testenv)
  endif

  # ExecuTorch unittest
  if executorch_support_is_available
    unittest_filter_executorch = executable('unittest_filter_executorch',
      join_paths('nnstreamer_filter_executorch', 'unittest_filter_executorch.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_executorch', unittest_filter_executorch, timeout: 120, env: testenv)
  endif

  # ExecuTorch Llama unittest
  if executorch_llama_support_is_available
    unittest_filter_executorch_llama = executable('unittest_filter_executorch_llama',
      join_paths('nnstreamer_filter_executorch_llama', 'unittest_filter_executorch_llama.cc'),
      dependencies: [nnstreamer_unittest_deps],
      install: get_option('install-test'),
      install_dir: unittest_install_dir
    )

    test('unittest_filter_executorch_llama', unittest_filter_executorch_llama, timeout: 120, env: testenv)
  endif

  # Run unittest_trainer
  unittest_trainer = executable('unittest_trainer',
    join_paths('nnstreamer_trainer', 'unittest_trainer.cc'),
    dependencies: [nnstreamer_unittest_deps],
    install: get_option('install-test'),
    install_dir: unittest_install_dir
  )

  test('unittest_trainer', unittest_trainer, env: testenv)

endif # gtest_dep.found()

tensor_filter_ext_enabled = tflite_support_is_available or \
    tflite2_support_is_available or \
    tf_support_is_available or \
    have_python3 or \
    pytorch_support_is_available or caffe2_support_is_available or \
    nnfw_runtime_support_is_available or get_option('enable-edgetpu') or \
    mvncsdk2_support_is_available or get_option('enable-openvino') or \
    mxnet_support_is_available or litert_support_is_available or \
    onnxruntime_support_is_available or tensorrt_support_is_available or \
    tensorrt10_support_is_available or tvm_support_is_available or \
    executorch_support_is_available or executorch_llama_support_is_available or \
    lua_support_is_available
if get_option('install-test') and tensor_filter_ext_enabled
  # host-only model generator scripts are not needed on target devices
  install_subdir('test_models', install_dir: unittest_install_dir,
    exclude_files: ['models/gen_mobilenet_v2_float.py', 'models/gen_add_one_224.py',
      'models/gen_dynamic_batch.py', 'models/gen_uint8_conv_chain.py'])
endif


# Install Unittest
if get_option('install-test')
  # tests/codegen is intentionally not installed: it runs tools/development/
  # nnstreamerCodeGenCustomFilter.py and compiles against gst/nnstreamer via
  # ../../ paths that exist only in the source tree.
  install_data('gen24bBMP.py', install_dir: unittest_install_dir)
  install_data('test_utils.py', install_dir: unittest_install_dir)
  install_data('get_available_port.py', install_dir: unittest_install_dir)
  install_subdir('gstreamer_join', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_converter', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_merge', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_decoder', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_decoder_boundingbox', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_decoder_image_segment', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_decoder_pose', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_decoder_tensor_region', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_demux', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_filter_custom', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_if', install_dir: unittest_install_dir)
  if tflite_support_is_available or tflite2_support_is_available
    install_subdir('nnstreamer_filter_tensorflow_lite', install_dir: unittest_install_dir)
  endif
  if tflite2_support_is_available
    install_subdir('nnstreamer_decoder_image_labeling', install_dir: unittest_install_dir)
    install_subdir('nnstreamer_filter_reload', install_dir: unittest_install_dir)
    install_subdir('nnstreamer_filter_tensorflow2_lite', install_dir: unittest_install_dir)
  endif
  if have_python3
    if flatbuf_support_is_available
      install_subdir('nnstreamer_converter_python3', install_dir: unittest_install_dir)
      install_subdir('nnstreamer_decoder_python3', install_dir: unittest_install_dir)
    endif
    install_subdir('nnstreamer_filter_python3', install_dir: unittest_install_dir)
  endif
  if tf_support_is_available
    install_subdir('nnstreamer_filter_tensorflow', install_dir: unittest_install_dir)
  endif
  if pytorch_support_is_available
    install_subdir('nnstreamer_filter_pytorch', install_dir: unittest_install_dir,
      exclude_directories: ['mock'],
      exclude_files: ['meson.build', 'unittest_filter_pytorch.cc',
        'unittest_filter_pytorch_mock.cc'])
  endif
  if caffe2_support_is_available
    install_subdir('nnstreamer_filter_caffe2', install_dir: unittest_install_dir)
  endif
  if ncnn_support_is_available
    install_subdir('nnstreamer_filter_ncnn', install_dir: unittest_install_dir)
  endif
  if deepview_rt_support_is_available
    install_subdir('nnstreamer_filter_deepview_rt', install_dir: unittest_install_dir)
  endif
  if flatbuf_support_is_available
    install_subdir('nnstreamer_flatbuf', install_dir: unittest_install_dir)
    install_subdir('nnstreamer_flexbuf', install_dir: unittest_install_dir)
  endif
  if protobuf_support_is_available
    install_subdir('nnstreamer_protobuf', install_dir: unittest_install_dir)
  endif
  if executorch_support_is_available
    # generateModel.py is a host-only fixture generator, as in test_models above
    install_subdir('nnstreamer_filter_executorch', install_dir: unittest_install_dir,
      exclude_files: ['generateModel.py'])
  endif
  if litert_support_is_available
    install_subdir('nnstreamer_filter_litert', install_dir: unittest_install_dir)
  endif
  if lua_support_is_available
    install_subdir('nnstreamer_filter_lua', install_dir: unittest_install_dir)
    # nnstreamer_sparse builds its sparse tensors with the lua filter
    install_subdir('nnstreamer_sparse', install_dir: unittest_install_dir)
  endif
  if onnxruntime_support_is_available
    install_subdir('nnstreamer_filter_onnxruntime', install_dir: unittest_install_dir)
  endif
  if tensorrt_support_is_available
    install_subdir('nnstreamer_filter_tensorrt', install_dir: unittest_install_dir)
  endif
  if tensorrt10_support_is_available
    install_subdir('nnstreamer_filter_tensorrt10', install_dir: unittest_install_dir)
  endif
  if tvm_support_is_available
    install_subdir('nnstreamer_filter_tvm', install_dir: unittest_install_dir)
  endif
  if grpc_support_is_available
    install_subdir('nnstreamer_grpc', install_dir: unittest_install_dir)
  endif
  install_subdir('nnstreamer_mux', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_rate', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_repo', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_repo_dynamicity', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_repo_lstm', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_repo_rnn', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_split', install_dir: unittest_install_dir)
  install_subdir('nnstreamer_octet_stream', install_dir: unittest_install_dir)
  install_subdir('transform_arithmetic', install_dir: unittest_install_dir)
  install_subdir('transform_clamp', install_dir: unittest_install_dir)
  install_subdir('transform_dimchg', install_dir: unittest_install_dir)
  install_subdir('transform_padding', install_dir: unittest_install_dir)
  install_subdir('transform_stand', install_dir: unittest_install_dir)
  install_subdir('transform_transpose', install_dir: unittest_install_dir)
  install_subdir('transform_typecast', install_dir: unittest_install_dir)
  if dali_support_is_available
    install_subdir('nnstreamer_filter_dali', install_dir: unittest_install_dir)
    create_dali_pipeline = executable('create_dali_pipeline',
      join_paths('nnstreamer_filter_dali', 'create_dali_pipeline.cc'),
      dependencies: [dali_dep, cuda_dep, cudart_dep],
      install: get_option('install-test'),
      install_dir: join_paths(unittest_install_dir, 'nnstreamer_filter_dali'),
    )
  endif
endif
