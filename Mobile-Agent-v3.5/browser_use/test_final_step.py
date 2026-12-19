import unittest
from unittest.mock import Mock

from agent import Agent


class FinalStepTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.agent = Agent.__new__(Agent)
        self.agent.messages = [{}]
        self.state = {"img_path": "last.png"}

    async def test_retry_until_usable_answer(self):
        answer = 'Action: Done\n<tool_call>{"name":"web","arguments":{"action":"answer","text":"Paris"}}</tool_call>'
        self.agent._step = Mock(side_effect=[
            None,
            "Action: Thinking",
            'Action: Wait\n<tool_call>{"name":"web","arguments":null}</tool_call>',
            'Action: Done\n<tool_call>{"name":"web","arguments":{"action":"answer"}}</tool_call>',
            answer,
        ])

        response, action, info, obs = await self.agent._handle_final_step(self.state, 5)

        self.assertEqual((response, action, obs), (answer, "answer", ""))
        self.assertEqual(info["tool_call"]["arguments"]["text"], "Paris")
        self.assertEqual(info["img_path"], "last.png")

    async def test_invalid_replies_reach_step_limit_answer(self):
        self.agent._step = Mock(return_value="No tool call")

        response, action, info, obs = await self.agent._handle_final_step(self.state, 5)

        self.assertEqual(self.agent._step.call_count, 5)
        self.assertEqual((action, obs), ("answer", ""))
        self.assertIn("step limit", info["tool_call"]["arguments"]["text"])
        self.assertEqual(info["img_path"], "last.png")
        self.assertEqual(self.agent._handle_response(response)[1], "SUCCESS")
