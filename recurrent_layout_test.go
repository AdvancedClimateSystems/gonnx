package gonnx

import (
	"math/rand"
	"testing"

	"github.com/advancedclimatesystems/gonnx/v2/internal/ops"
	"github.com/advancedclimatesystems/gonnx/v2/onnx"
	"github.com/advancedclimatesystems/gonnx/v2/tensor"
	"github.com/stretchr/testify/assert"
)

// TestRecurrentBatchFirst compares a batch in the batch first layout with running every
// sequence of that batch on its own, for which both layouts store the data identically.
func TestRecurrentBatchFirst(t *testing.T) {
	const batch, steps, inputSize, hidden = 3, 4, 2, 5

	operators, err := resolveOpset(ops.LayoutVersion)
	assert.NoError(t, err)

	for name, gates := range map[string]int{"RNN": 1, "GRU": 3, "LSTM": 4} {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			x := randomValues(r, batch*steps*inputSize)
			h := randomValues(r, batch*hidden)
			c := randomValues(r, batch*hidden)
			w := tensor.New(randomValues(r, gates*hidden*inputSize), 1, gates*hidden, inputSize)
			recurrent := tensor.New(randomValues(r, gates*hidden*hidden), 1, gates*hidden, hidden)

			inputs := func(x, h, c *tensor.Tensor) []*tensor.Tensor {
				inputs := []*tensor.Tensor{x, w, recurrent, nil, nil, h}
				if name == "LSTM" {
					inputs = append(inputs, c, nil)
				}

				return inputs
			}

			run := func(layout int64, inputs []*tensor.Tensor) []*tensor.Tensor {
				operator := operators[name]()
				assert.NoError(t, operator.Init(&onnx.NodeProto{
					Attribute: []*onnx.AttributeProto{
						{Name: "hidden_size", I: hidden},
						{Name: "layout", I: layout},
					},
					Output: []string{"Y", "Y_h", "Y_c"},
				}))

				outputs, err := operator.Apply(inputs)
				assert.NoError(t, err)

				return outputs
			}

			outputs := run(1, inputs(
				tensor.New(x, batch, steps, inputSize),
				tensor.New(h, batch, 1, hidden),
				tensor.New(c, batch, 1, hidden),
			))

			assert.Equal(t, tensor.Shape{batch, steps, 1, hidden}, outputs[0].Shape())

			for _, state := range outputs[1:] {
				assert.Equal(t, tensor.Shape{batch, 1, hidden}, state.Shape())
			}

			for b := 0; b < batch; b++ {
				single := run(0, inputs(
					tensor.New(x[b*steps*inputSize:][:steps*inputSize], steps, 1, inputSize),
					tensor.New(h[b*hidden:][:hidden], 1, 1, hidden),
					tensor.New(c[b*hidden:][:hidden], 1, 1, hidden),
				))

				for i, expected := range single {
					size := expected.Size()
					actual := tensor.Data[float32](outputs[i])[b*size:][:size]
					assert.InDeltaSlice(t, expected.Data(), actual, 1e-6)
				}
			}
		})
	}
}

func TestRecurrentLayoutUnsupported(t *testing.T) {
	for _, name := range []string{"RNN", "GRU", "LSTM"} {
		for opset, layout := range map[int64]int64{13: 1, 14: 2} {
			operators, err := resolveOpset(opset)
			assert.NoError(t, err)

			err = operators[name]().Init(&onnx.NodeProto{
				Attribute: []*onnx.AttributeProto{{Name: ops.LayoutAttr, I: layout}},
			})
			assert.Error(t, err)
		}
	}
}

func randomValues(r *rand.Rand, size int) []float32 {
	values := make([]float32, size)
	for i := range values {
		values[i] = r.Float32()*2 - 1
	}

	return values
}
