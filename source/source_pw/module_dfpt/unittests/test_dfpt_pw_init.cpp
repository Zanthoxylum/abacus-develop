#include "dfpt_test_tool.h"
#include "source_pw/module_dfpt/dfpt_pw_impl.h"

namespace ModuleDFPT
{
void DFPTResponseTest::prepare_q_mesh(int symmetry_mode)
{
    ModuleSymmetry::Symmetry::symm_flag = symmetry_mode;
    cell_.atoms[0].taud.resize(1);
    driver_.set_qfile("");
    driver_.set_qmesh(3, 1, 1);
    impl().full_kmesh_fractional_ = {{0, 0, 0}};
    impl().setup_q_list(cell_);
}

TEST_F(DFPTResponseTest, FullMeshKeepsModeDataAndDropsPreviousStarSelection)
{
    prepare_q_mesh(0);
    ASSERT_EQ(driver_.get_nq(), 3);
    for (int iq = 0; iq < driver_.get_nq(); ++iq)
    {
        EXPECT_NEAR(driver_.get_qvec(iq).x, iq / 3.0, 1e-12);
        EXPECT_GT(data().get_nirr(iq), 0);
    }

    // Switching off symmetry must restore an independent solve at the last q.
    prepare_q_mesh(-1);
    const DFPT_PW::ResponseResult result = driver_.run_report();
    ASSERT_TRUE(result.ok) << result.message;
    EXPECT_GT(data().get_current_iter(2, 0), 0);
    EXPECT_TRUE(data().get_converged(2, 0));
}
} // namespace ModuleDFPT
