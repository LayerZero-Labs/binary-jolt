//! The M lane's pool honours `MAGNETAR_M_LANE_THREADS` (specs/binary-jolt/jolt/J13-fs.md J13.2; `runtime::workers`).
//! A binary of its own: the variable is read once, when the pool is first built.

use binary_jolt::runtime::workers;

#[test]
fn the_lane_pool_honours_its_thread_count() {
    std::env::set_var("MAGNETAR_M_LANE_THREADS", "3");
    assert_eq!(workers::m_lane_threads(), 3);
    assert_eq!(workers::m_lane().current_num_threads(), 3);
    let names: Vec<String> = workers::m_lane().broadcast(|_| std::thread::current().name().unwrap_or_default().to_string());
    assert_eq!(names.len(), 3);
    assert!(names.iter().all(|n| n.starts_with("magnetar-m-lane-")), "{names:?}");
}
