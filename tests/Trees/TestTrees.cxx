#include <gtest/gtest.h>

#include "DecisionTree.hxx"
#include "RandomForest.hxx"
#include "GradientBoosting.hxx"
#include "XGBoost.hxx"

int main(int argc, char **argv) {

   ::testing::InitGoogleTest(&argc, argv);
   return RUN_ALL_TESTS();
}
