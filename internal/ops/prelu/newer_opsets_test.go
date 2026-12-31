package prelu

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

// TestPReluNewerOpsets checks the versions of prelu of the newer opsets. These only add
// data types that are not supported, so they behave like the version before them.
func TestPReluNewerOpsets(t *testing.T) {
	for _, version := range []int64{16} {
		op := preluVersions[version]()
		assert.Equal(t, int(version), op.Version())
		assert.Nil(t, op.Init(ops.EmptyNodeProto()))

		inputs, err := op.ValidateInputs([]*tensor.Tensor{
			ops.TensorWithBackingFixture([]float32{-2, 3}, 2),
			ops.TensorWithBackingFixture([]float32{0.5, 0.5}, 2),
		})
		assert.Nil(t, err)

		res, err := op.Apply(inputs)
		assert.Nil(t, err)
		assert.Equal(t, []float32{-1, 3}, res[0].Data())
	}
}
