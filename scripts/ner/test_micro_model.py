import unittest

import micro_explain as explain
import micro_train as train
import torch


class MicroTests(unittest.TestCase):
    def test_cue_requires_pointer_and_context(self):
        span = {'type':'ИМЯ','start':10}
        self.assertEqual(explain.reason('Его зовут Иван',span,4)['cue'],'зовут')
        self.assertIsNone(explain.reason('Его зовут Иван',span,0))
        self.assertIsNone(explain.reason('Имя.      Иван',span,0))
        self.assertIsNone(explain.reason('Не имя:   Иван',span,3))

    def test_packed_bits(self):
        data={'lengths':torch.tensor([1,2]),'features':[torch.ones(3,24),
            torch.tensor([[5]+[0]*78]*3,dtype=torch.uint8),torch.ones(3),torch.ones(3)]}
        _, hints, mask, tags, _=next(train.batches(data,'cpu'))
        self.assertEqual(hints.shape,(2,2,630))
        self.assertEqual(hints[0,0,:4].tolist(),[1,0,1,0])
        self.assertFalse(mask[0,1])
        self.assertEqual(tags[0,1],-100)

    def test_width_scaling(self):
        for width, multiplier in ((128,1),(256,2)):
            model=train.build(width,True)
            self.assertEqual(model.tags.width_mult(),multiplier)
            opt=train.mup.MuAdamW(model.parameters(),lr=.001)
            self.assertEqual(sorted(g['lr'] for g in opt.param_groups),[.001/multiplier,.001])
