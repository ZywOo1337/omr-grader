"""Regress the card2 -> card3 workflow and prevent stale GUI results."""
from concurrent.futures import Future
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

from gui import OMRWindow
from omr import ROOT, save_image


class GUIRegressionTests(unittest.TestCase):
    def setUp(self):
        self.root = tk.Tk()
        self.root.withdraw()
        self.window = OMRWindow(self.root)

    def tearDown(self):
        self.window.close()

    def finish_processing(self):
        def check():
            if self.window.busy:
                self.root.after(50, check)
            else:
                self.root.quit()
        timeout = self.root.after(20000, self.root.quit)
        self.root.after(50, check)
        self.root.mainloop()
        self.root.after_cancel(timeout)
        self.assertFalse(self.window.busy, "GUI worker timed out")

    def test_switch_card2_to_card3_then_fail_without_stale_results(self):
        window = self.window
        window.template.set("card2")
        window.change_template()
        window.run()
        self.finish_processing()
        self.assertEqual(window.result["score"], 75)
        self.assertEqual(len(window.table.get_children()), 20)

        window.template.set("card3")
        window.change_template()
        self.assertEqual(Path(window.path.get()), ROOT / "data" / "card3.png")
        self.assertEqual(window.answers.get(), window.templates["card3"]["answer_key"])
        self.assertIsNone(window.result)
        self.assertIsNone(window.report)
        self.assertIsNone(window.output)
        self.assertFalse(window.table.get_children())
        window.run()
        self.finish_processing()
        self.assertEqual(window.result["template_id"], "card3")
        self.assertEqual(window.result["score"], 40)
        self.assertEqual(len(window.table.get_children()), 20)

        # Deliberately request the wrong layout: no earlier score or report may
        # remain visible after the expected recognition error.
        window.path.set(str(ROOT / "data" / "card2.png"))
        with patch("gui.messagebox.showerror") as error:
            window.run()
            self.finish_processing()
        error.assert_called_once()
        self.assertIn("card2.png", error.call_args.args[1])
        self.assertIn("card3", error.call_args.args[1])
        self.assertIsNone(window.result)
        self.assertIsNone(window.report)
        self.assertIsNone(window.output)
        self.assertFalse(window.table.get_children())

    def test_custom_photo_is_preserved_when_template_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "my_photo.png"
            save_image(path, np.full((220, 300, 3), 240, np.uint8))
            self.window.path.set(str(path))
            self.window.template.set("card3")
            self.window.change_template()
            self.assertEqual(Path(self.window.path.get()), path)

    def test_worker_result_is_discarded_after_inputs_change(self):
        window = self.window
        window.active_inputs = window.input_signature()
        window.busy = True
        window.answers.set("A" * 8)
        old_future = Future()
        old_future.set_result({"stale": True})
        window.poll(old_future)
        self.assertFalse(window.busy)
        self.assertIsNone(window.result)
        self.assertIsNone(window.output)
        self.assertIn("输入已改变", window.status.get())


if __name__ == "__main__":
    unittest.main(verbosity=2)
