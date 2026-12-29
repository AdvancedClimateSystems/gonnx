package lstm

import (
	"math/rand"
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestLSTMBatchMajorLayout checks that layout 1 gives the results of the default layout
// with the batch and sequence dimensions swapped, for inputs where a plain reshape of
// those dimensions would give different results.
func TestLSTMBatchMajorLayout(t *testing.T) {
	const (
		seqLength  = 4
		batchSize  = 3
		inputSize  = 2
		hiddenSize = 5
	)

	r := rand.New(rand.NewSource(14))

	// The inputs in the default layout; the states are the inputs from index 5.
	inputs := []*tensor.Tensor{
		ops.RandomFloat32TensorFixture(r, seqLength, batchSize, inputSize),
		ops.RandomFloat32TensorFixture(r, 1, 4*hiddenSize, inputSize),
		ops.RandomFloat32TensorFixture(r, 1, 4*hiddenSize, hiddenSize),
		ops.RandomFloat32TensorFixture(r, 1, 2*4*hiddenSize),
		nil,
		ops.RandomFloat32TensorFixture(r, 1, batchSize, hiddenSize),
		ops.RandomFloat32TensorFixture(r, 1, batchSize, hiddenSize),
		nil,
	}

	batchMajorInputs := make([]*tensor.Tensor, len(inputs))
	copy(batchMajorInputs, inputs)

	for _, i := range []int{0, 5, 6} {
		swapped, err := ops.Transpose(inputs[i], 1, 0, 2)
		require.NoError(t, err)

		batchMajorInputs[i] = swapped
	}

	node := func(attrs ...*onnx.AttributeProto) *onnx.NodeProto {
		return &onnx.NodeProto{
			Attribute: append([]*onnx.AttributeProto{{Name: "hidden_size", I: hiddenSize}}, attrs...),
			Output:    []string{"Y", "Y_h", "Y_c"},
		}
	}

	timeMajor := lstmVersions[14]()
	require.NoError(t, timeMajor.Init(node()))

	expected, err := timeMajor.Apply(inputs)
	require.NoError(t, err)

	batchMajor := lstmVersions[14]()
	require.NoError(t, batchMajor.Init(node(&onnx.AttributeProto{Name: "layout", I: 1})))

	res, err := batchMajor.Apply(batchMajorInputs)
	require.NoError(t, err)
	require.Len(t, res, len(expected))

	// Y is [batch_size, seq_length, num_directions, hidden_size].
	expectedY, err := ops.Transpose(expected[0], 2, 0, 1, 3)
	require.NoError(t, err)

	assert.Equal(t, tensor.Shape{batchSize, seqLength, 1, hiddenSize}, res[0].Shape())
	assert.Equal(t, expectedY.Data(), res[0].Data())

	// The states are [batch_size, num_directions, hidden_size].
	for i := 1; i < len(expected); i++ {
		expectedState, err := ops.Transpose(expected[i], 1, 0, 2)
		require.NoError(t, err)

		assert.Equal(t, tensor.Shape{batchSize, 1, hiddenSize}, res[i].Shape())
		assert.Equal(t, expectedState.Data(), res[i].Data())
	}
}

func TestLSTMLayoutInit(t *testing.T) {
	layout := func(value int64) *onnx.NodeProto {
		return &onnx.NodeProto{Attribute: []*onnx.AttributeProto{{Name: "layout", I: value}}}
	}

	// The layout attribute does not exist before opset 14.
	old := lstmVersions[7]()
	assert.Equal(t, ops.ErrInvalidAttribute("layout", old), old.Init(layout(1)))

	op := lstmVersions[14]()
	assert.NoError(t, op.Init(layout(0)))
	assert.NoError(t, op.Init(layout(1)))
	assert.Equal(t, ops.ErrUnsupportedAttribute("layout", op), op.Init(layout(2)))
}
