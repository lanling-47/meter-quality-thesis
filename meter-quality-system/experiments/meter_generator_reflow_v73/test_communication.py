"""Mechanism invariants, using synthetic unit parameters, never label counts."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from communication import Process, interface_state


class TestForward(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(Path(__file__).with_name('protocol.json').read_text(encoding='utf8'))['communication']
        self.g=Process(SimpleNamespace(C={'comm_trials':200}),self.cfg)
        self.rng=np.random.default_rng(72)
        self.a=dict(healthy_reserve=.7,contact_memory=.8)
        self.rd=dict(refresh=self.rng.random(200),open=self.rng.random(200),drop=self.rng.random(200),
                     comm=self.rng.random(200),rx_noise=self.rng.normal(size=200),round_drift=0.)

    def failures(self,joint=0,device=0,power=0):
        d=np.zeros(8)
        d[[3,6,5]]=joint,device,power
        return self.g.communication(self.a,self.rd,d,np.ones(8))

    def test_source_separation(self):
        b=dict(paste=.8,rs_lot_margin=.52)
        def f(b):
            return interface_state(b,.6,.04,.3,-.5,self.cfg)[:2]
        joint,device=f(b)
        self.assertGreater(joint,0)
        self.assertGreater(device,0)
        self.assertEqual(f(dict(b,paste=-.8)),(0.,device))
        self.assertEqual(f(dict(b,rs_lot_margin=.88)),(joint,0.))

    def test_union_and_channel_specific_intervention(self):
        for power in [0,.2,1.0]:
            j=self.failures(joint=1,power=power)
            e=self.failures(device=.75,power=power)
            both=self.failures(joint=1,device=.75,power=power)
            np.testing.assert_array_equal(both,j|e)
            self.assertTrue((both&~e).any())
            self.assertTrue((both&~j).any())
            for k in ['joint','device','power']:
                args=dict(joint=1,device=.75,power=power)
                args[k]*=.35
                self.assertFalse((self.failures(**args)&~both).any())

    def test_persistent_contact(self):
        self.rd.update(open=np.ones(200),drop=np.zeros(200),comm=np.ones(200),
                       rx_noise=np.zeros(200),refresh=np.zeros(200))
        self.rd['open'][0]=0.
        self.rd['refresh'][5]=1.
        np.testing.assert_array_equal(np.flatnonzero(self.failures(joint=1)),np.arange(5))
        self.assertFalse(self.failures().any())

    def test_supply_interaction(self):
        self.rd.update(comm=np.ones(200),rx_noise=np.zeros(200))
        self.assertFalse(self.failures(device=.7).any())
        self.assertFalse(self.failures(power=1.).any())
        self.assertTrue(self.failures(device=.7,power=1.).all())


if __name__=='__main__':
    unittest.main()
