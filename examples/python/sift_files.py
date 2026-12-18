"""The SIFT1M files and the parameters their index files are built with."""

import struct

import fastgann


base_path = "sift/sift_base.fvecs"
query_path = "sift/sift_query.fvecs"
truth_path = "sift/sift_groundtruth.ivecs"
csv_path = "sift/sift.csv"


def base():
    """The base vectors, read from base_path."""
    return fastgann.Vectors(path=base_path, type=fastgann.DataType.Float32)  # Float32 for .fvecs, Uint8 for .bvecs


def graph_params():
    """The graph uses SymphonyQG's builder, as for the paper's graphs."""
    params = fastgann.GraphParams()
    params.degree = 32     # out-degree of each node, a multiple of 32
    params.ef = 400        # candidates kept per node during graph construction
    params.iterations = 3  # refinement passes over all nodes, at least 2
    params.threads = 0     # CPU threads, 0 for all
    return params


def codebook_params():
    """The codebook of the quantized distances."""
    params = fastgann.CodebookParams()
    params.quantizer = fastgann.Quantizer.RaBitQ  # RaBitQ, TurboQuant (L2 only), PQ or OPQ
    params.bits = 0       # 0 for auto, or RaBitQ 1, 2, 4, 6 or 8; TurboQuant 2, 4 or 6; PQ and OPQ 4 or 8, required
    params.subspaces = 0  # PQ and OPQ, required: a multiple of 32 (4 bits) or 16 (8 bits), at most the dimension
    params.metric = fastgann.Metric.L2            # L2 or InnerProduct
    return params


def cache_rank_params():
    """Out-of-core only: the cache rank, the order in which nodes enter the GPU cache."""
    params = fastgann.CacheRankParams()
    params.method = fastgann.CacheRankMethod.HopDegreePath  # HopDegreePath or InDegree
    params.hops = 4        # nodes within this many hops of the entry rank first
    params.in_degree = 0   # minimum in-degree that ranks next, 0 for twice the graph degree
    params.path_steps = 2  # length of the walks counted into each node
    return params


def file_dim(path):
    """The dimension of a .fvecs or .bvecs file: the int32 that starts each row."""
    try:
        with open(path, "rb") as file:
            header = file.read(4)
    except OSError as error:
        raise RuntimeError(f"Cannot read the dimension of {path}") from error
    if len(header) != 4:
        raise RuntimeError(f"Cannot read the dimension of {path}")
    dim, = struct.unpack("=i", header)
    if dim <= 0:
        raise RuntimeError(f"Cannot read the dimension of {path}")
    return dim


def graph_path():
    """The graph file, named by its degree: sift/sift.deg32.graph."""
    return f"sift/sift.deg{graph_params().degree}.graph"


def codebook_path():
    """The codebook file, named by quantizer, bits, PQ subspaces and metric: sift/sift.rabitq4.l2.codebook,
    sift/sift.pq8x32.l2.codebook."""
    params = codebook_params()
    names = {fastgann.Quantizer.RaBitQ: "rabitq", fastgann.Quantizer.TurboQuant: "turbo",
             fastgann.Quantizer.PQ: "pq", fastgann.Quantizer.OPQ: "opq"}
    pq = params.quantizer in (fastgann.Quantizer.PQ, fastgann.Quantizer.OPQ)
    # auto bits are named by the width they pick for this base
    bits = params.bits or fastgann.model_bits(params.quantizer, file_dim(base_path))
    shape = f"{bits}x{params.subspaces}" if pq else f"{bits}"
    metric = "l2" if params.metric == fastgann.Metric.L2 else "ip"
    return f"sift/sift.{names[params.quantizer]}{shape}.{metric}.codebook"


def cache_rank_path():
    """The cache rank file, named by the degree of the graph it ranks: sift/sift.deg32.hubrank."""
    return f"sift/sift.deg{graph_params().degree}.hubrank"
