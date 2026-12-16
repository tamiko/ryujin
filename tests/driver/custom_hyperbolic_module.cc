//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#include "isentropic_vortex.h"

#include <ryujin/driver/environment.h>
#include <ryujin/driver/scheduler.h>
#include <ryujin/driver/simulation.h>
#include <ryujin/euler/hyperbolic_description.h>
#include <ryujin/stub/parabolic_module.h>
#include <ryujin/typed/hyperbolic_module.h>
#include <ryujin/typed/solution_transfer.template.h>

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

//
// Test a Simulation with a custom hyperbolic module that derives from the
// HyperbolicModule of ryujin and replaces a single step of the explicit
// Euler step: LowOrderModule skips the high-order update. We run the
// computation once with the HyperbolicModule of ryujin and the limiter
// iterations set to zero, and once with LowOrderModule and the default
// limiter iterations. Both have to produce identical results.
//

using namespace ryujin;
using namespace dealii;

using PD = StubParabolicDescription;

constexpr int dim = 2;
using Number = NUMBER;


template <int dim, typename Number>
class LowOrderModule final
    : public HyperbolicModule<Euler::HyperbolicDescription, dim, Number>
{
public:
  using HyperbolicModule<Euler::HyperbolicDescription, dim, Number>::
      HyperbolicModule;

private:
  void
  high_order_update(StateVector<Number> & /*new_state_vector*/) const override
  {
    /* Keep the low-order update. */
  }
};


/*
 * The Euler equations with LowOrderModule as hyperbolic module:
 */
struct LowOrderDescription : Euler::HyperbolicDescription {
  template <int dim, typename Number>
  using HyperbolicModule = LowOrderModule<dim, Number>;
};


/*
 * Run a Simulation with the hyperbolic description HD, print the norms of
 * the final state, and return them.
 */
template <typename HD>
std::pair<double, double> run(const std::string &name,
                              const std::string &extra_parameters)
{
  std::stringstream parameters;
  parameters << "subsection A - Scheduler\n"
             << "  set basename   = " << name << "\n"
             << "  set final time = 0.1\n"
             << "  set align time steps = false\n"
             << "end\n"
             << isentropic_vortex_parameters << extra_parameters;

  std::pair<double, double> norms;

  {
    Simulation<dim, dim, Number, HD, PD> simulation(MPI_COMM_WORLD);
    Scheduler<Number> scheduler(
        MPI_COMM_WORLD, {&simulation}, {}, [](const std::string &) {});

    ParameterAcceptor::initialize(parameters);
    scheduler.run();

    const auto &final_state = simulation.state_vector().state;
    final_state.template copy_to_memory_space<dealii::MemorySpace::Host>();

    const auto &state = final_state.deal_ii_vector();
    norms = {state.l1_norm(), state.l2_norm()};

    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << name << ": l1 = " << std::scientific << std::setprecision(8)
                << norms.first << ", l2 = " << norms.second << std::endl;
  }

  ParameterAcceptor::clear();
  return norms;
}


int main(int argc, char *argv[])
{
  Environment environment(argc, argv);

  const auto high_order = run<Euler::HyperbolicDescription>("high order", "");

  const auto stock =
      run<Euler::HyperbolicDescription>("stock",
                                        "subsection F - HyperbolicModule\n"
                                        "  subsection limiter\n"
                                        "    set iterations = 0\n"
                                        "  end\n"
                                        "end\n");

  const auto custom = run<LowOrderDescription>("custom", "");

  /* The low-order computations perform the same arithmetic: */
  AssertThrow(stock == custom, ExcMessage("The results differ."));
  AssertThrow(stock != high_order, ExcMessage("The results do not differ."));

  return 0;
}
