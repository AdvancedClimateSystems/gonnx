package reshape

import "github.com/advancedclimatesystems/gonnx/v2/internal/ops"

var reshapeVersions = ops.OperatorVersions{
	5:  ops.NewOperatorConstructor(newReshape, 5, reshapeTypeConstraints),
	13: ops.NewOperatorConstructor(newReshape, 13, reshapeTypeConstraints),
	14: ops.NewOperatorConstructor(newReshape, 14, reshapeTypeConstraints),
	19: ops.NewOperatorConstructor(newReshape, 19, reshapeTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return reshapeVersions
}
