package constantofshape

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var constantOfShapeVersions = ops.OperatorVersions{
	9:  ops.NewOperatorConstructor(newConstantOfShape, 9, constantOfShapeTypeConstraints),
	20: ops.NewOperatorConstructor(newConstantOfShape, 20, constantOfShapeTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return constantOfShapeVersions
}
