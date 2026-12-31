package constantofshape

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

// TestConstantOfShapeNewerOpsets checks the versions of constantofshape of the newer opsets. These only add
// data types that are not supported, so they behave like the version before them.
func TestConstantOfShapeNewerOpsets(t *testing.T) {
	for _, version := range []int64{20} {
		op := constantOfShapeVersions[version]()
		assert.Equal(t, int(version), op.Version())
		assert.Nil(t, op.Init(ops.EmptyNodeProto()))

		inputs, err := op.ValidateInputs([]*tensor.Tensor{
			ops.TensorWithBackingFixture([]int64{2}, 1),
		})
		assert.Nil(t, err)

		res, err := op.Apply(inputs)
		assert.Nil(t, err)
		assert.Equal(t, []float32{0, 0}, res[0].Data())
	}
}
