# The C++ examples: build the index files, then search them.
foreach(example IN ITEMS build search)
    add_executable(${example} ${example}.cpp)
    target_link_libraries(${example} PRIVATE fastgann)
    set_target_properties(${example} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/examples)
endforeach()
