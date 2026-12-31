package cast

import (
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

func TestCastSaturateInit(t *testing.T) {
	to := &onnx.AttributeProto{Name: "to", I: int64(tensor.Float64)}
	saturate := &onnx.AttributeProto{Name: "saturate", I: 0}

	cast := castVersions[19]()
	assert.Nil(t, cast.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{to}}))
	assert.Nil(t, cast.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{to, saturate}}))
	assert.Nil(t, cast.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{saturate, to}}))

	// 'to' stays required.
	err := cast.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{saturate}})
	assert.Equal(t, ops.ErrInvalidAttributeCount(1, 1, cast), err)

	err = cast.Init(ops.EmptyNodeProto())
	assert.Equal(t, ops.ErrInvalidAttributeCount(1, 0, cast), err)

	// 'saturate' does not exist before opset 19.
	old := castVersions[13]()
	err = old.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{to, saturate}})
	assert.Equal(t, ops.ErrInvalidAttribute("saturate", old), err)
}

func TestCastSaturate(t *testing.T) {
	cast := castVersions[19]()
	assert.Nil(t, cast.Init(&onnx.NodeProto{Attribute: []*onnx.AttributeProto{
		{Name: "to", I: int64(tensor.Int64)},
		{Name: "saturate", I: 1},
	}}))

	res, err := cast.Apply([]*tensor.Tensor{ops.TensorWithBackingFixture([]float32{1.5, -2.5, 3}, 3)})
	assert.Nil(t, err)
	assert.Equal(t, []int64{1, -2, 3}, res[0].Data())
}
