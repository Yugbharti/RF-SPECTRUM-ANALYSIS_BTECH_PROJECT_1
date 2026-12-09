import assert from "node:assert/strict";
import test from "node:test";
import { fmtDb, fmtDuration, fmtHz, fmtPercent } from "../lib/formatters.ts";

test("fmtHz formats Hz, kHz, MHz, and GHz cleanly", () => {
  assert.equal(fmtHz(500), "500.0 Hz");
  assert.equal(fmtHz(200_000), "200 kHz");
  assert.equal(fmtHz(1_500_000), "1.500 MHz");
  assert.equal(fmtHz(2_400_000_000), "2.400 GHz");
  assert.equal(fmtHz(-150_000), "-150 kHz");
});

test("fmtDb handles numbers and null", () => {
  assert.equal(fmtDb(12.345), "12.35 dB");
  assert.equal(fmtDb(null), "N/A");
  assert.equal(fmtDb(undefined), "N/A");
});

test("fmtDuration and fmtPercent format units", () => {
  assert.equal(fmtDuration(0.00025), "250.0 us");
  assert.equal(fmtDuration(0.016384), "16.38 ms");
  assert.equal(fmtDuration(1.5), "1.500 s");
  assert.equal(fmtPercent(0.875), "87.5%");
});
