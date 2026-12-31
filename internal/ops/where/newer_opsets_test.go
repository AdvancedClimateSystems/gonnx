package where

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

// TestWhereNewerOpsets checks the versions of where of the newer opsets. These only add
// data types that are not supported, so they behave like the version before them.
func TestWhereNewerOpsets(t *testing.T) {
	for _, version := range []int64{16} {
		op := whereVersions[version]()
		assert.Equal(t, int(version), op.Version())
		assert.Nil(t, op.Init(ops.EmptyNodeProto()))

		inputs, err := op.ValidateInputs([]*tensor.Tensor{
			ops.TensorWithBackingFixture([]bool{true, false}, 2),
			ops.TensorWithBackingFixture([]float32{1, 2}, 2),
			ops.TensorWithBackingFixture([]float32{3, 4}, 2),
		})
		assert.Nil(t, err)

		res, err := op.Apply(inputs)
		assert.Nil(t, err)
		assert.Equal(t, []float32{1, 4}, res[0].Data())
	}
}
