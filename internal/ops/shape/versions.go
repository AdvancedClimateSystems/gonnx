package shape

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var shapeVersions = ops.OperatorVersions{
	1:  ops.NewOperatorConstructor(newShape, 1, shapeTypeConstraints),
	13: ops.NewOperatorConstructor(newShape, 13, shapeTypeConstraints),
	15: ops.NewOperatorConstructor(newShape, 15, shapeTypeConstraints),
	19: ops.NewOperatorConstructor(newShape, 19, shapeTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return shapeVersions
}
