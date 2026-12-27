use math_agent_core::*;

fn main() {
    let mut fp = AgentRuntime::new(FreeProbability::new(1.0), 100.0, 1e-9);
    let r = fp.run(&[0.5, 1.0, 2.0, 0.25]);
    println!("free-probability: variance={:.6} halt={:?}", fp.state(), r.halt);

    let mut ig = AgentRuntime::new(InformationGeometry::new(0.0, 2.0, 0.25), 100.0, 1e-9);
    ig.run(&[4.0; 8]);
    println!("information-geometry: mu={:.6} sigma={:.6}", ig.state().0, ig.state().1);

    let src: Vec<f64> = (0..16).map(|i| i as f64 / 4.0).collect();
    let tgt: Vec<f64> = (0..16).map(|i| 2.0 + (i as f64).sqrt()).collect();
    println!("optimal-transport: W2={:.6}", OptimalTransport::w2(&src, &tgt));

    println!("proving_checksum={:016x}", proving_checksum());
}
