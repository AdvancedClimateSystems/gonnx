package equal

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

// TestEqualNewerOpsets checks the versions of equal of the newer opsets. These only add
// data types that are not supported, so they behave like the version before them.
func TestEqualNewerOpsets(t *testing.T) {
	for _, version := range []int64{19} {
		op := equalVersions[version]()
		assert.Equal(t, int(version), op.Version())
		assert.Nil(t, op.Init(ops.EmptyNodeProto()))

		inputs, err := op.ValidateInputs([]*tensor.Tensor{
			ops.TensorWithBackingFixture([]int64{1, 2}, 2),
			ops.TensorWithBackingFixture([]int64{1, 3}, 2),
		})
		assert.Nil(t, err)

		res, err := op.Apply(inputs)
		assert.Nil(t, err)
		assert.Equal(t, []bool{true, false}, res[0].Data())
	}
}
