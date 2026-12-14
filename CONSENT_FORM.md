# INFORMED CONSENT FORM — AUTOMATED ATTENDANCE FACE RECOGNITION STUDY
**Course:** Artificial Intelligence (BSCS-5B) — Complex Computing Problem (CCP)  
**Institution:** Department of Computer Science, Bahria University, Lahore Campus  
**Student Investigators:** Yashfa Aslam (03-168252-017), Zara Bashir (03-168252-016), Qusain Bakhtiar  

## 1. Purpose of Data Collection
You are invited to participate voluntarily in an academic prototype evaluating a privacy-preserving Automated Classroom Attendance System. Your facial samples will be used solely to test face detection, embedding matching, and presentation attack (anti-spoofing) accuracy under realistic classroom conditions.

## 2. What Data Is Collected & How It Is Protected
- **Biometric Templates Only:** Raw enrollment photographs are processed locally on an offline laptop CPU to extract a 128-dimensional mathematical face embedding and are **immediately discarded** after enrollment (not retained in the production database).
- **Encryption:** Stored embeddings are encrypted at rest using **Fernet AES symmetric encryption** inside a password-protected local SQLite database (`attendance_secure.db`) with audit access logging.
- **No Third-Party Sharing:** No facial images or templates will be uploaded to public clouds, social media, or external servers.

## 3. Retention Period & Right to Withdraw
- **Retention Period:** All enrolled templates and test images will be permanently deleted upon completion and grading of the Fall 2026 AI course (maximum **90 days** from enrollment).
- **Voluntary Withdrawal & Deletion:** Participation is strictly voluntary and has no impact on your university grades. You may withdraw at any time without giving a reason and request immediate deletion of your biometric template via the system's **Delete Student Data** feature.

## 4. Participant Declaration
- [ ] I confirm that I am 18 years of age or older and voluntarily consent to participate.
- [ ] I understand what biometric data is collected, how it is encrypted, and that it will be deleted at the end of the semester.
- [ ] I understand I can withdraw consent and have my data erased at any time.

**Participant Full Name:** ___________________________  
**Enrollment / Roll No:** ___________________________  
**Role:** [ ] Enrolled Identity  [ ] Unknown / Impostor Test  [ ] Spoof Test Volunteer  
**Participant Signature:** ___________________________  **Date:** _______________  
**Researcher Signature:** ___________________________  **Date:** _______________