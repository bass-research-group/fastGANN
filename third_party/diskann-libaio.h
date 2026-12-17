#pragma once
// Stands in for libaio's header when fastGANN compiles DiskANN's in-memory builder: DiskANN's headers name this type
// for their SSD reader, which fastGANN does not compile, so libaio need not be installed.
typedef struct io_context* io_context_t;
