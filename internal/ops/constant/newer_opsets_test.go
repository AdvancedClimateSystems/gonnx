package constant

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

// TestConstantNewerOpsets checks the versions of constant of the newer opsets. These only
// add data types that are not supported, so they behave like the version before them.
func TestConstantNewerOpsets(t *testing.T) {
	op := constantVersions[19]()
	assert.Equal(t, 19, op.Version())

	err := op.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "value_floats", Floats: []float32{0.1, 0.2}}}})
	assert.Nil(t, err)

	res, err := op.Apply([]*tensor.Tensor{})
	assert.Nil(t, err)
	assert.Equal(t, []float32{0.1, 0.2}, res[0].Data())
}
