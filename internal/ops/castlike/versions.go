package castlike

import (
	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
)

var castLikeVersions = ops.OperatorVersions{
	15: ops.NewOperatorConstructor(newCastLike, 15, castLikeTypeConstraints),
	19: ops.NewOperatorConstructor(newCastLike, 19, castLikeTypeConstraints),
}

func GetVersions() ops.OperatorVersions {
	return castLikeVersions
}
