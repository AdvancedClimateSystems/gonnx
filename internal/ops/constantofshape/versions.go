package constantofshape

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var constantOfShapeVersions = ops.OperatorVersions{
	9: ops.NewOperatorConstructor(newConstantOfShape, 9, constantOfShapeTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return constantOfShapeVersions
}
