#include <gtest/gtest.h>

#include "LinearModel.hxx"
#include "PolyReg.hxx"
#include "Histogram.hxx"
#include "GLM.hxx"
#include "GaussianProcess.hxx"

int main(int argc, char **argv) {

   ::testing::InitGoogleTest(&argc, argv);
   return RUN_ALL_TESTS();
}
