package greaterorequal

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

// TestGreaterOrEqualNewerOpsets checks the versions of greaterorequal of the newer opsets. These only add
// data types that are not supported, so they behave like the version before them.
func TestGreaterOrEqualNewerOpsets(t *testing.T) {
	for _, version := range []int64{16} {
		op := greaterOrEqualVersions[version]()
		assert.Equal(t, int(version), op.Version())
		assert.Nil(t, op.Init(ops.EmptyNodeProto()))

		inputs, err := op.ValidateInputs([]*tensor.Tensor{
			ops.TensorWithBackingFixture([]float32{1, 2, 3}, 3),
			ops.TensorWithBackingFixture([]float32{2, 2, 2}, 3),
		})
		assert.Nil(t, err)

		res, err := op.Apply(inputs)
		assert.Nil(t, err)
		assert.Equal(t, []bool{false, true, true}, res[0].Data())
	}
}
