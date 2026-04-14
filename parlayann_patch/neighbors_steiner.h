// Modified neighbors.h for Steiner point experiment.
// Changes: ANN() and ANN_Quantized() accept and pass through n_base parameter.

#include <algorithm>

#include "../utils/beamSearch.h"
#include "../utils/check_nn_recall.h"
#include "../utils/parse_results.h"
#include "../utils/mips_point.h"
#include "../utils/euclidian_point.h"
#include "../utils/jl_point.h"
#include "../utils/stats.h"
#include "../utils/types.h"
#include "../utils/graph.h"
#include "index.h"
#include "parlay/parallel.h"
#include "parlay/primitives.h"
#include "parlay/random.h"

namespace parlayANN {

template<typename PointRange, typename QPointRange, typename QQPointRange, typename indexType>
void ANN_Quantized(Graph<indexType> &G, long k, BuildParams &BP,
                   PointRange &Query_Points, QPointRange &Q_Query_Points, QQPointRange &QQ_Query_Points,
                   groundTruth<indexType> GT, char *res_file,
                   bool graph_built,
                   PointRange &Points, QPointRange &Q_Points, QQPointRange &QQ_Points,
                   long n_base = 0) {  // <-- NEW
  parlay::internal::timer t("ANN");

  bool verbose = BP.verbose;
  using findex = knn_index<QPointRange, QQPointRange, indexType>;
  findex I(BP);
  indexType start_point;
  double idx_time;
  stats<unsigned int> BuildStats(G.size());
  if(graph_built){
    idx_time = 0;
    start_point = 0;
  } else{
    I.build_index(G, Q_Points, QQ_Points, BuildStats);
    start_point = 0;
    idx_time = t.next_time();
  }
  if (BP.graph_stats)
    print_graph_statistics(G, start_point);

  std::string name = "Vamana";
  std::string params =
    "R = " + std::to_string(BP.R) + ", L = " + std::to_string(BP.L);
  auto [avg_deg, max_deg] = graph_stats_(G);
  auto vv = BuildStats.visited_stats();
  std::cout << "Average visited: " << vv[0] << ", Tail visited: " << vv[1]
            << std::endl;
  Graph_ G_(name, params, G.size(), avg_deg, max_deg, idx_time);
  G_.print();

  long build_num_distances = parlay::reduce(parlay::map(BuildStats.distances,
                                                        [] (auto x) {return (long) x;}));

  if(Query_Points.size() != 0) {
    search_and_parse(G_, G,
                     Points, Query_Points,
                     Q_Points, Q_Query_Points,
                     QQ_Points, QQ_Query_Points,
                     GT,
                     res_file, k, false, start_point,
                     verbose, BP.Q, BP.rerank_factor, BP.batch_factor,
                     n_base);  // <-- pass n_base
  }
}

template<typename Point, typename PointRange_, typename indexType>
void ANN(Graph<indexType> &G, long k, BuildParams &BP,
         PointRange_ &Query_Points,
         groundTruth<indexType> GT, char *res_file,
         bool graph_built, PointRange_ &Points,
         long n_base = 0) {  // <-- NEW
  if (BP.quantize != 0) {
    std::cout << "quantizing build and first pass of search to 1 byte" << std::endl;
    if constexpr (Point::is_metric) {
      using QT = uint8_t;
      using QPoint = Euclidian_Point<QT>;
      using QPR = PointRange<QPoint>;
      QPR Q_Points(Points);
      QPR Q_Query_Points(Query_Points, Q_Points.params);
      if (BP.quantize == 1) {
         ANN_Quantized(G, k, BP, Query_Points, Q_Query_Points, Q_Query_Points,
                       GT, res_file, graph_built, Points, Q_Points, Q_Points, n_base);
      }
      else if (BP.quantize == 3) {
        using QQPoint = Euclidean_JL_Sparse_Point<1024>;
        using QQPR = PointRange<QQPoint>;
        QQPR QQ_Points(Points);
        QQPR QQ_Query_Points(Query_Points, QQ_Points.params);
        ANN_Quantized(G, k, BP, Query_Points, Q_Query_Points, QQ_Query_Points,
                      GT, res_file, graph_built, Points, Q_Points, QQ_Points, n_base);
      }
    } else {
      std::cout << "hello" << std::endl;
      using QT = int8_t;
      using QPoint = Quantized_Mips_Point<8,true,255>;
      using QPR = PointRange<QPoint>;
      QPR Q_Points(Points);
      QPR Q_Query_Points(Query_Points, Q_Points.params);
      if (BP.quantize == 1) {
        ANN_Quantized(G, k, BP, Query_Points, Q_Query_Points, Q_Query_Points,
                      GT, res_file, graph_built, Points, Q_Points, Q_Points, n_base);
      } else if (BP.quantize == 5) {
        using QQPoint = Mips_JL_Sparse_Point<1024>;
        using QQPR = PointRange<QQPoint>;
        QQPR QQ_Points(Points);
        QQPR QQ_Query_Points(Query_Points, QQ_Points.params);
        ANN_Quantized(G, k, BP, Query_Points, Q_Query_Points, QQ_Query_Points,
                      GT, res_file, graph_built, Points, Q_Points, QQ_Points, n_base);
      }
    }
  } else {
    ANN_Quantized(G, k, BP, Query_Points, Query_Points, Query_Points,
                  GT, res_file, graph_built, Points, Points, Points, n_base);
  }
}

} // end namespace
