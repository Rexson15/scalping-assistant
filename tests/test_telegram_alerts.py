import unittest
from dataclasses import replace
from unittest.mock import patch

from datetime import datetime

from telegram_alerts import (
    AlertCandidate,
    AlertDigest,
    AlertSection,
    TelegramAlerter,
)


class TelegramAlerterTests(unittest.TestCase):
    def candidate(self):
        return AlertCandidate(
            state="Developing",
            index="NIFTY",
            symbol="NIFTY26NOV25750CE",
            option_type="CE",
            setup="H1",
            entry_trigger=100.0,
            stop_loss=95.0,
            target_1=105.0,
            target_2=110.0,
            score=12,
            confirmations=("4/4 indicators",),
            strike=27500,
            underlying_spot=27520.0,
        )

    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_CHAT_ID": "12345",
        },
    )
    def test_formats_alert_content(self):
        alerter = TelegramAlerter()
        message = alerter.format_message(self.candidate())

        self.assertIn("🟡 WATCH — NIFTY 27,500 CE", message)
        self.assertIn("Entry ₹100.00 | Stop ₹95.00", message)
        self.assertIn("T1 ₹105.00 | T2 ₹110.00", message)
        self.assertIn("Alert only · no auto-order", message)
        self.assertNotIn("Confirmations:", message)
        self.assertNotIn("Strategy:", message)

    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_CHAT_ID": "12345",
        },
    )
    def test_formats_trigger_and_stop_as_clear_buy_and_exit_actions(self):
        alerter = TelegramAlerter()
        candidate = replace(
            self.candidate(),
            state="TRIGGERED",
            option_type="PE",
            last_bar_time=datetime(2026, 11, 20, 12, 39),
            strike=25750,
            underlying_spot=25784.35,
        )
        buy_message = alerter.format_message(candidate)
        exit_message = alerter.format_message(replace(
            candidate,
            state="INVALIDATED",
            reason="A candle since the trigger touched the stop-loss.",
        ))

        self.assertIn("🟢 BUY — NIFTY 25,750 PE", buy_message)
        self.assertIn("Spot 25,784.35", buy_message)
        self.assertIn("Time 12:39", buy_message)
        self.assertIn("🔴 SELL / EXIT — NIFTY 25,750 PE", exit_message)
        self.assertIn("🛑 Stop hit", exit_message)
        target_message = alerter.format_message(replace(
            candidate,
            state="TARGET HIT",
            reason="A later candle hit target 2.",
        ))
        self.assertIn("✅ TARGET HIT — NIFTY 25,750 PE", target_message)
        self.assertIn("🎯 Target 2 hit", target_message)

    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_CHAT_ID": "12345",
        },
    )
    def test_deduplicates_identical_alerts(self):
        alerter = TelegramAlerter()
        candidate = self.candidate()

        with patch.object(
            alerter,
            "api",
            return_value={"ok": True},
        ) as api:
            self.assertTrue(alerter.send(candidate))
            self.assertFalse(alerter.send(candidate))
            api.assert_called_once()

    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_CHAT_ID": "12345",
        },
    )
    def test_digest_formats_only_the_best_pick_as_a_compact_alert(self):
        alerter = TelegramAlerter()
        candidate = self.candidate()
        digest = AlertDigest(
            sections=(
                AlertSection(
                    index="NIFTY",
                    expiry="2026-11-23",
                    underlying_spot=25000.0,
                    as_of=datetime(2026, 11, 20, 10, 0),
                    itm=candidate,
                    atm=None,
                    otm=None,
                ),
            ),
            best_index="NIFTY",
            best_category="ITM",
            best_candidate=candidate,
        )

        message = alerter.format_digest(digest)

        self.assertIn("🟡 WATCH — NIFTY 27,500 CE", message)
        self.assertNotIn("ITM:", message)
        self.assertNotIn("Confirmations:", message)

    @patch.dict(
        "os.environ",
        {
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_CHAT_ID": "12345",
        },
    )
    def test_sends_grouped_digest_once(self):
        alerter = TelegramAlerter()
        candidate = self.candidate()
        digest = AlertDigest(
            sections=(
                AlertSection(
                    index="NIFTY",
                    expiry="2026-11-23",
                    underlying_spot=25000.0,
                    as_of=datetime(2026, 11, 20, 10, 0),
                    itm=candidate,
                    atm=None,
                    otm=None,
                ),
            ),
            best_index="NIFTY",
            best_category="ITM",
            best_candidate=candidate,
        )

        with patch.object(
            alerter,
            "api",
            return_value={"ok": True},
        ) as api:
            self.assertTrue(alerter.send_digest(digest))
            self.assertFalse(alerter.send_digest(digest))
            api.assert_called_once()


if __name__ == "__main__":
    unittest.main()
