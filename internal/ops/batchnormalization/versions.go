package batchnormalization

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var batchNormalizationVersions = ops.OperatorVersions{
	7:  ops.NewOperatorConstructor(newBatchNormalization, 7, batchNormalizationTypeConstraints),
	9:  ops.NewOperatorConstructor(newBatchNormalization, 9, batchNormalizationTypeConstraints),
	14: ops.NewOperatorConstructor(newBatchNormalization, 14, batchNormalizationTypeConstraints),
	15: ops.NewOperatorConstructor(newBatchNormalization, 15, batchNormalizationTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return batchNormalizationVersions
}
